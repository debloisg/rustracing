//! Triangle meshes — the *only* geometry in v2. Spheres, boxes and planes are
//! all built as meshes of triangles (constructors below), so the renderer has
//! exactly one primitive to intersect: a triangle. That uniformity is what
//! keeps the hot path monomorphic (no `dyn`) and GPU-shaped.
//!
//! Each mesh owns its own flat BVH (the "BLAS"), built once in `new` — the
//! per-polygon acceleration we settled on. Submesh materials live in `materials`
//! and each triangle carries a slot index into it.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

use crate::v2::bvh::Bvh;
use crate::v2::material::Material;
use crate::v2::math::{Aabb, EulerRot, Mat4, Quat, Ray, Vec2, Vec3, Vec3A};
use crate::v2::parser;
use crate::v2::texture::Textures;

#[derive(Clone, Copy)]
pub struct Vertex {
    pub pos: Vec3A,
    pub normal: Vec3A,
    pub uv: Vec2,
}

#[derive(Clone, Copy)]
pub struct Tri {
    pub v: [u32; 3],
    pub material: u16, // slot into Mesh::materials
}

/// Result of a ray meeting a mesh — attributes already interpolated.
pub struct MeshHit {
    pub t: f32,
    pub point: Vec3A,
    pub normal: Vec3A,
    pub uv: Vec2,
    pub material: Material,
}

pub struct Mesh {
    vertices: Vec<Vertex>,
    tris: Vec<Tri>,
    materials: Vec<Material>,
    bvh: Bvh,
}

impl Mesh {
    /// The one entry door: builds the BVH over the triangles once.
    pub fn new(vertices: Vec<Vertex>, tris: Vec<Tri>, materials: Vec<Material>) -> Mesh {
        let mut bounds = Vec::with_capacity(tris.len());
        let mut centroids = Vec::with_capacity(tris.len());
        for tri in &tris {
            let a = vertices[tri.v[0] as usize].pos;
            let b = vertices[tri.v[1] as usize].pos;
            let c = vertices[tri.v[2] as usize].pos;
            bounds.push(Aabb {
                min: a.min(b).min(c),
                max: a.max(b).max(c),
            });
            centroids.push((a + b + c) / 3.0);
        }
        let bvh = Bvh::build(&bounds, &centroids);
        Mesh {
            vertices,
            tris,
            materials,
            bvh,
        }
    }

    // Geometry exposed for flattening into the GPU scene (`SceneGpu`).
    pub(crate) fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    pub(crate) fn tris(&self) -> &[Tri] {
        &self.tris
    }

    pub(crate) fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub fn hit(&self, ray: &Ray) -> Option<MeshHit> {
        self.bvh.traverse(ray, |prim| {
            let tri = self.tris[prim as usize];
            let a = &self.vertices[tri.v[0] as usize];
            let b = &self.vertices[tri.v[1] as usize];
            let c = &self.vertices[tri.v[2] as usize];
            let (t, u, v) = moller_trumbore(ray, a.pos, b.pos, c.pos)?;
            let w = 1.0 - u - v;
            let mut normal = (a.normal * w + b.normal * u + c.normal * v).normalize();
            if normal.dot(ray.dir) > 0.0 {
                normal = -normal; // face the incoming ray
            }
            let uv = a.uv * w + b.uv * u + c.uv * v;
            Some((
                t,
                MeshHit {
                    t,
                    point: ray.at(t),
                    normal,
                    uv,
                    material: self.materials[tri.material as usize],
                },
            ))
        })
    }

    /// World-space average of the centroids of every triangle whose material
    /// satisfies `pred` — e.g. "where are the headlights?". `None` if nothing
    /// matches. Lets a scene attach lights to actual geometry instead of
    /// hardcoded coordinates that break when the object is re-posed.
    pub fn material_centroid(&self, pred: impl Fn(&Material) -> bool) -> Option<Vec3A> {
        let mut sum = Vec3A::ZERO;
        let mut n = 0u32;
        for tri in &self.tris {
            if pred(&self.materials[tri.material as usize]) {
                let a = self.vertices[tri.v[0] as usize].pos;
                let b = self.vertices[tri.v[1] as usize].pos;
                let c = self.vertices[tri.v[2] as usize].pos;
                sum += (a + b + c) / 3.0;
                n += 1;
            }
        }
        (n > 0).then(|| sum / n as f32)
    }

    // --- Primitive constructors: the old shapes, as triangle meshes ---

    /// UV sphere.
    pub fn sphere(center: Vec3A, radius: f32, material: Material, stacks: usize, slices: usize) -> Mesh {
        let mut verts = Vec::with_capacity((stacks + 1) * (slices + 1));
        for i in 0..=stacks {
            let phi = std::f32::consts::PI * (i as f32 / stacks as f32); // 0..π (top→bottom)
            let (sp, cp) = phi.sin_cos();
            for j in 0..=slices {
                let theta = std::f32::consts::TAU * (j as f32 / slices as f32);
                let (st, ct) = theta.sin_cos();
                let dir = Vec3A::new(sp * ct, cp, sp * st);
                verts.push(Vertex {
                    pos: center + dir * radius,
                    normal: dir,
                    uv: Vec2::new(j as f32 / slices as f32, 1.0 - i as f32 / stacks as f32),
                });
            }
        }
        let row = slices + 1;
        let mut tris = Vec::with_capacity(stacks * slices * 2);
        for i in 0..stacks {
            for j in 0..slices {
                let tl = (i * row + j) as u32;
                let tr = (i * row + j + 1) as u32;
                let bl = ((i + 1) * row + j) as u32;
                let br = ((i + 1) * row + j + 1) as u32;
                tris.push(Tri { v: [tl, bl, tr], material: 0 });
                tris.push(Tri { v: [tr, bl, br], material: 0 });
            }
        }
        Mesh::new(verts, tris, vec![material])
    }

    /// Axis-aligned box (a "3D rectangle"), from opposite corners.
    pub fn cuboid(min: Vec3A, max: Vec3A, material: Material) -> Mesh {
        let (x0, y0, z0) = (min.x, min.y, min.z);
        let (x1, y1, z1) = (max.x, max.y, max.z);
        let c = |x, y, z| Vec3A::new(x, y, z);
        let mut verts = Vec::with_capacity(24);
        let mut tris = Vec::with_capacity(12);
        let faces = [
            // (normal, four CCW corners seen from outside)
            (Vec3A::Z, [c(x0, y0, z1), c(x1, y0, z1), c(x1, y1, z1), c(x0, y1, z1)]),
            (-Vec3A::Z, [c(x1, y0, z0), c(x0, y0, z0), c(x0, y1, z0), c(x1, y1, z0)]),
            (Vec3A::X, [c(x1, y0, z1), c(x1, y0, z0), c(x1, y1, z0), c(x1, y1, z1)]),
            (-Vec3A::X, [c(x0, y0, z0), c(x0, y0, z1), c(x0, y1, z1), c(x0, y1, z0)]),
            (Vec3A::Y, [c(x0, y1, z1), c(x1, y1, z1), c(x1, y1, z0), c(x0, y1, z0)]),
            (-Vec3A::Y, [c(x0, y0, z0), c(x1, y0, z0), c(x1, y0, z1), c(x0, y0, z1)]),
        ];
        for (normal, corners) in faces {
            push_quad(&mut verts, &mut tris, corners, normal, 0);
        }
        Mesh::new(verts, tris, vec![material])
    }

    /// A bounded plane: the parallelogram spanned by `edge_u`, `edge_v` at
    /// `origin`. Normal = `edge_u × edge_v`.
    pub fn quad(origin: Vec3A, edge_u: Vec3A, edge_v: Vec3A, material: Material) -> Mesh {
        let normal = edge_u.cross(edge_v).normalize();
        let mut verts = Vec::with_capacity(4);
        let mut tris = Vec::with_capacity(2);
        push_quad(
            &mut verts,
            &mut tris,
            [origin, origin + edge_u, origin + edge_u + edge_v, origin + edge_v],
            normal,
            0,
        );
        Mesh::new(verts, tris, vec![material])
    }

    /// Load a Wavefront OBJ (with its MTL + textures) as a mesh, keeping every
    /// material. `position`/`rotation_deg`/`scale` centre the mesh on the
    /// origin, fit the largest extent to `scale`, then rotate and move it.
    pub fn from_obj(
        path: &str,
        position: Vec3A,
        rotation_deg: Vec3A,
        scale: f32,
        textures: &mut Textures,
    ) -> Result<Mesh, Box<dyn Error>> {
        Mesh::from_obj_filtered(path, position, rotation_deg, scale, textures, &[], &[])
    }

    /// Like `from_obj`, but:
    /// - drops every face whose material name starts with any entry in `skip`
    ///   (e.g. a model's studio backdrop / lights), and
    /// - forces every material whose name starts with a `glow` prefix to emit
    ///   that colour (e.g. make the headlights glow).
    ///
    /// Fit + placement are computed from the *kept* geometry, so the remaining
    /// object still centres correctly after the environment is stripped.
    pub fn from_obj_filtered(
        path: &str,
        position: Vec3A,
        rotation_deg: Vec3A,
        scale: f32,
        textures: &mut Textures,
        skip: &[&str],
        glow: &[(&str, Vec3A)],
    ) -> Result<Mesh, Box<dyn Error>> {
        let t_parse = std::time::Instant::now();
        let obj = parser::parse_obj(path)?;
        eprintln!("[perf]     parse_obj: {:.3?}", t_parse.elapsed());

        let (materials, name_to_slot) = match &obj.mtllib {
            Some(lib) => {
                let mtl_path = Path::new(path).parent().unwrap_or(Path::new(".")).join(lib);
                parser::load_mtl(mtl_path.to_str().unwrap_or(lib), textures)?
            }
            None => (Vec::new(), HashMap::new()),
        };
        let mut materials = if materials.is_empty() {
            vec![Material::matte(Vec3A::splat(0.8))]
        } else {
            materials
        };
        // Force chosen materials to emit light, matched by name prefix.
        for &(prefix, color) in glow {
            for (name, &slot) in &name_to_slot {
                if name.starts_with(prefix) {
                    materials[slot].emissive = color;
                }
            }
        }

        // Per obj-material-name: which mesh slot it maps to, and whether to drop it.
        let remap: Vec<u16> = obj
            .material_names
            .iter()
            .map(|n| *name_to_slot.get(n).unwrap_or(&0) as u16)
            .collect();
        let skipped: Vec<bool> = obj
            .material_names
            .iter()
            .map(|n| skip.iter().any(|s| n.starts_with(s)))
            .collect();

        // De-index kept faces; positions/normals stay in model space for now.
        let mut map: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut verts: Vec<Vertex> = Vec::new();
        let mut tris: Vec<Tri> = Vec::new();
        let has_normals = !obj.normals.is_empty();

        for face in &obj.faces {
            let mi = face.material as usize;
            if skipped.get(mi).copied().unwrap_or(false) {
                continue;
            }
            let slot = remap.get(mi).copied().unwrap_or(0);

            let mut idx = [0u32; 3];
            for (k, fv) in face.verts.iter().enumerate() {
                let key = (fv.v, fv.vt.unwrap_or(u32::MAX), fv.vn.unwrap_or(u32::MAX));
                idx[k] = *map.entry(key).or_insert_with(|| {
                    let normal = fv.vn.map(|ni| obj.normals[ni as usize]).unwrap_or(Vec3A::ZERO);
                    let uv = fv.vt.map(|ti| obj.uvs[ti as usize]).unwrap_or(Vec2::ZERO);
                    verts.push(Vertex {
                        pos: obj.positions[fv.v as usize],
                        normal,
                        uv,
                    });
                    (verts.len() - 1) as u32
                });
            }
            tris.push(Tri { v: idx, material: slot });
        }

        // Fit + place from the kept vertices only, then bake into the mesh.
        let mut bmin = Vec3A::splat(f32::INFINITY);
        let mut bmax = Vec3A::splat(f32::NEG_INFINITY);
        for v in &verts {
            bmin = bmin.min(v.pos);
            bmax = bmax.max(v.pos);
        }
        let center = (bmin + bmax) * 0.5;
        let fit = scale / (bmax - bmin).max_element().max(1e-6);
        let rot = Quat::from_euler(
            EulerRot::XYZ,
            rotation_deg.x.to_radians(),
            rotation_deg.y.to_radians(),
            rotation_deg.z.to_radians(),
        );
        let transform = Mat4::from_scale_rotation_translation(Vec3::splat(fit), rot, Vec3::from(position))
            * Mat4::from_translation(Vec3::from(-center));

        for v in &mut verts {
            v.pos = transform.transform_point3a(v.pos);
            v.normal = transform.transform_vector3a(v.normal).normalize_or_zero();
        }
        if !has_normals {
            for tri in &tris {
                let p0 = verts[tri.v[0] as usize].pos;
                let n = (verts[tri.v[1] as usize].pos - p0)
                    .cross(verts[tri.v[2] as usize].pos - p0)
                    .normalize_or_zero();
                for &vi in &tri.v {
                    verts[vi as usize].normal = n;
                }
            }
        }

        let t_bvh = std::time::Instant::now();
        let mesh = Mesh::new(verts, tris, materials);
        eprintln!("[perf]     Mesh::new (per-mesh BVH, wasted on GPU path): {:.3?}", t_bvh.elapsed());
        Ok(mesh)
    }
}

fn push_quad(verts: &mut Vec<Vertex>, tris: &mut Vec<Tri>, p: [Vec3A; 4], normal: Vec3A, slot: u16) {
    let base = verts.len() as u32;
    let uvs = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];
    for i in 0..4 {
        verts.push(Vertex { pos: p[i], normal, uv: uvs[i] });
    }
    tris.push(Tri { v: [base, base + 1, base + 2], material: slot });
    tris.push(Tri { v: [base, base + 2, base + 3], material: slot });
}

/// Möller–Trumbore ray/triangle intersection. Returns `(t, u, v)` barycentrics
/// (`u` for vertex b, `v` for c, `1-u-v` for a).
fn moller_trumbore(ray: &Ray, a: Vec3A, b: Vec3A, c: Vec3A) -> Option<(f32, f32, f32)> {
    const EPS: f32 = 1e-6;
    let e1 = b - a;
    let e2 = c - a;
    let p = ray.dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < EPS {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = ray.origin - a;
    let u = tvec.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(e1);
    let v = ray.dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t > EPS { Some((t, u, v)) } else { None }
}
