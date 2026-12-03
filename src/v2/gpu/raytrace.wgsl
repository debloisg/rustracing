// The v2 shading model on the GPU: one thread per pixel, iterative reflection
// (recursion unrolled into a throughput loop), a single flat BVH over all scene
// triangles. Layouts mirror the `#[repr(C)]` structs in `scene.rs` exactly.

struct Camera {
    pos: vec3<f32>,
    _p0: f32,
    right: vec3<f32>,
    _p1: f32,
    up: vec3<f32>,
    _p2: f32,
    forward: vec3<f32>,
    fov: f32,
};

struct Viewport {
    width: u32,
    height: u32,
    depth: u32,
    aspect: f32,
};

struct Globals {
    camera: Camera,
    viewport: Viewport,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    tile: vec4<u32>, // tile.x = first framebuffer row of this dispatch
};

struct Vertex {
    pos_u: vec4<f32>, // pos.xyz, uv.x
    nrm_v: vec4<f32>, // normal.xyz, uv.y
};

struct Tri {
    v: vec4<u32>, // v0, v1, v2, material
};

struct Material {
    albedo: vec3<f32>,
    metalness: f32,
    emissive: vec3<f32>,
    roughness: f32,
    albedo_map: i32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct Node {
    aabb_min: vec3<f32>,
    first: u32,
    aabb_max: vec3<f32>,
    count: u32,
    second: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct Light {
    pos: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    cos_outer: f32,
    dir: vec3<f32>,
    cos_inner: f32,
};

struct TexDesc {
    offset: u32,
    width: u32,
    height: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;
@group(0) @binding(4) var<storage, read> nodes: array<Node>;
@group(0) @binding(5) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read> lights: array<Light>;
@group(0) @binding(7) var<storage, read> texels: array<u32>;
@group(0) @binding(8) var<storage, read> tex_descs: array<TexDesc>;
@group(0) @binding(9) var<storage, read_write> framebuffer: array<u32>;

const EPS: f32 = 1e-6;
const INF: f32 = 1e30;

struct Hit {
    point: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    material: u32,
};

// Möller–Trumbore. Writes (t, u, v) barycentrics on hit.
fn tri_hit(o: vec3<f32>, d: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>,
           t: ptr<function, f32>, u: ptr<function, f32>, v: ptr<function, f32>) -> bool {
    let e1 = b - a;
    let e2 = c - a;
    let p = cross(d, e2);
    let det = dot(e1, p);
    if (abs(det) < EPS) { return false; }
    let inv = 1.0 / det;
    let tvec = o - a;
    let uu = dot(tvec, p) * inv;
    if (uu < 0.0 || uu > 1.0) { return false; }
    let q = cross(tvec, e1);
    let vv = dot(d, q) * inv;
    if (vv < 0.0 || uu + vv > 1.0) { return false; }
    let tt = dot(e2, q) * inv;
    if (tt <= EPS) { return false; }
    *t = tt;
    *u = uu;
    *v = vv;
    return true;
}

// Slab test; returns the near t (may be negative) or INF on a miss.
fn aabb_hit(bmin: vec3<f32>, bmax: vec3<f32>, o: vec3<f32>, inv: vec3<f32>) -> f32 {
    let t0 = (bmin - o) * inv;
    let t1 = (bmax - o) * inv;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    let t_near = max(lo.x, max(lo.y, lo.z));
    let t_far = min(hi.x, min(hi.y, hi.z));
    if (t_near <= t_far && t_far >= 0.0) { return t_near; }
    return INF;
}

fn closest_hit(o: vec3<f32>, d: vec3<f32>, hit: ptr<function, Hit>) -> bool {
    let inv = 1.0 / d;
    var stack: array<u32, 64>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    var best_t = INF;
    var best_prim = 0u;
    var best_u = 0.0;
    var best_v = 0.0;
    var found = false;

    while (sp > 0) {
        sp = sp - 1;
        let node = nodes[stack[sp]];
        // `aabb_hit` returns INF on a miss, so cull with `>=`: a missed node
        // (INF) is skipped even while `best_t` is still INF (no hit yet). With
        // `>`, `INF > INF` is false, so miss rays would descend the whole tree —
        // ~187 node visits balloons to ~992k on a million-node scene, stalling
        // the GPU past its hang watchdog.
        if (aabb_hit(node.aabb_min, node.aabb_max, o, inv) >= best_t) { continue; }
        if (node.count > 0u) {
            let end = node.first + node.count;
            for (var k = node.first; k < end; k = k + 1u) {
                let prim = order[k];
                let tri = tris[prim].v;
                var t: f32;
                var u: f32;
                var v: f32;
                if (tri_hit(o, d, vertices[tri.x].pos_u.xyz, vertices[tri.y].pos_u.xyz,
                            vertices[tri.z].pos_u.xyz, &t, &u, &v) && t < best_t) {
                    best_t = t;
                    best_prim = prim;
                    best_u = u;
                    best_v = v;
                    found = true;
                }
            }
        } else {
            stack[sp] = node.first;
            sp = sp + 1;
            stack[sp] = node.second;
            sp = sp + 1;
        }
    }

    if (!found) { return false; }

    let tri = tris[best_prim].v;
    let va = vertices[tri.x];
    let vb = vertices[tri.y];
    let vc = vertices[tri.z];
    let w = 1.0 - best_u - best_v;
    var normal = normalize(va.nrm_v.xyz * w + vb.nrm_v.xyz * best_u + vc.nrm_v.xyz * best_v);
    if (dot(normal, d) > 0.0) { normal = -normal; }
    let uv = vec2<f32>(va.pos_u.w, va.nrm_v.w) * w
        + vec2<f32>(vb.pos_u.w, vb.nrm_v.w) * best_u
        + vec2<f32>(vc.pos_u.w, vc.nrm_v.w) * best_v;

    (*hit).point = o + d * best_t;
    (*hit).normal = normal;
    (*hit).uv = uv;
    (*hit).material = tri.w;
    return true;
}

// Any-hit for shadows. Emissive surfaces don't occlude (matches the CPU tracer).
fn occluded(o: vec3<f32>, l: vec3<f32>, dist: f32) -> bool {
    let inv = 1.0 / l;
    var stack: array<u32, 64>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    while (sp > 0) {
        sp = sp - 1;
        let node = nodes[stack[sp]];
        if (aabb_hit(node.aabb_min, node.aabb_max, o, inv) > dist) { continue; }
        if (node.count > 0u) {
            let end = node.first + node.count;
            for (var k = node.first; k < end; k = k + 1u) {
                let prim = order[k];
                let tri = tris[prim].v;
                let m = materials[tri.w];
                if (dot(m.emissive, m.emissive) > 0.0) { continue; }
                var t: f32;
                var u: f32;
                var v: f32;
                if (tri_hit(o, l, vertices[tri.x].pos_u.xyz, vertices[tri.y].pos_u.xyz,
                            vertices[tri.z].pos_u.xyz, &t, &u, &v) && t < dist) {
                    return true;
                }
            }
        } else {
            stack[sp] = node.first;
            sp = sp + 1;
            stack[sp] = node.second;
            sp = sp + 1;
        }
    }
    return false;
}

fn sample_tex(id: u32, uv: vec2<f32>) -> vec3<f32> {
    let desc = tex_descs[id];
    let u = uv.x - floor(uv.x);
    let vy = 1.0 - uv.y;
    let v = vy - floor(vy);
    let x = min(u32(u * f32(desc.width)), desc.width - 1u);
    let y = min(u32(v * f32(desc.height)), desc.height - 1u);
    let p = texels[desc.offset + y * desc.width + x];
    return vec3<f32>(f32((p >> 16u) & 0xffu), f32((p >> 8u) & 0xffu), f32(p & 0xffu)) / 255.0;
}

fn sky(d: vec3<f32>) -> vec3<f32> {
    let t = 0.5 * (normalize(d).y + 1.0);
    return globals.sky_horizon.xyz * (1.0 - t) + globals.sky_zenith.xyz * t;
}

fn trace(origin: vec3<f32>, direction: vec3<f32>, depth: u32) -> vec3<f32> {
    var o = origin;
    var d = direction;
    var color = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);

    for (var i: u32 = 0u; i <= depth; i = i + 1u) {
        var hit: Hit;
        if (!closest_hit(o, d, &hit)) {
            color = color + throughput * sky(d);
            break;
        }
        let m = materials[hit.material];
        var albedo = m.albedo;
        if (m.albedo_map >= 0) {
            albedo = albedo * sample_tex(u32(m.albedo_map), hit.uv);
        }
        let n = hit.normal;
        let surface = hit.point + n * 1e-3;
        var local = m.emissive;

        let diffuse_k = 1.0 - m.metalness;
        if (diffuse_k > 0.0) {
            let count = arrayLength(&lights);
            for (var li = 0u; li < count; li = li + 1u) {
                let light = lights[li];
                let to_light = light.pos - hit.point;
                let dist = length(to_light);
                let ldir = to_light / dist;
                if (!occluded(surface, ldir, dist)) {
                    let ndl = max(dot(n, ldir), 0.0);
                    // Spotlight cone: 1 inside the inner cone, ramp to 0 by the
                    // outer. `-ldir` is the light→surface direction. Point lights
                    // use a cone that always evaluates to 1.
                    let spot = clamp((dot(light.dir, -ldir) - light.cos_outer)
                        / (light.cos_inner - light.cos_outer), 0.0, 1.0);
                    local = local + albedo * light.color * (light.intensity / (dist * dist) * ndl * diffuse_k * spot);
                }
            }
        }
        color = color + throughput * local;

        if (m.metalness > 0.0 && i < depth) {
            d = d - n * (2.0 * dot(d, n));
            o = surface;
            throughput = throughput * albedo * m.metalness;
        } else {
            break;
        }
    }
    return color;
}

fn pack(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.x, 0.0, 1.0) * 255.0);
    let g = u32(clamp(c.y, 0.0, 1.0) * 255.0);
    let b = u32(clamp(c.z, 0.0, 1.0) * 255.0);
    return (r << 16u) | (g << 8u) | b;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = globals.viewport.width;
    let h = globals.viewport.height;
    let row = gid.y + globals.tile.x;
    if (gid.x >= w || row >= h) { return; }

    let cam = globals.camera;
    let uu = f32(gid.x) / f32(w) - 0.5;
    let vv = 0.5 - f32(row) / f32(h);
    let half_w = tan(radians(cam.fov * 0.5)) * 2.0;
    let half_h = half_w / globals.viewport.aspect;
    let dir = cam.forward + cam.right * (uu * half_w) + cam.up * (vv * half_h);

    let color = trace(cam.pos, dir, globals.viewport.depth);
    framebuffer[row * w + gid.x] = pack(color);
}
