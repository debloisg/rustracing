//! GPU-side value objects: `#[repr(C)]` mirrors of the CPU entities, each built
//! by a `From` conversion, plus `SceneGpu` — the whole scene flattened into the
//! contiguous arrays the WGSL tracer walks.
//!
//! The CPU keeps per-mesh BVHs (its BLAS); the GPU wants one tree. So `SceneGpu`
//! de-references every mesh into global vertex/triangle/material arrays and
//! rebuilds a single BVH over all triangles — reusing the geometry-agnostic
//! `Bvh::build`. Field layouts are hand-padded to std140/std430 (`vec3` aligns
//! to 16) so the bytes match the shader structs exactly.

use bytemuck::{Pod, Zeroable};

use crate::v2::bvh::Bvh;
use crate::v2::camera::Camera;
use crate::v2::material::Material;
use crate::v2::math::{to_u32, Aabb};
use crate::v2::mesh::Vertex;
use crate::v2::scene::{Light, Scene};
use crate::v2::viewport::Viewport;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraGpu {
    pos: [f32; 3],
    _pad0: f32,
    right: [f32; 3],
    _pad1: f32,
    up: [f32; 3],
    _pad2: f32,
    forward: [f32; 3],
    fov: f32, // slots into the 4th lane of the forward vec4
}

impl From<&Camera> for CameraGpu {
    fn from(camera: &Camera) -> Self {
        let (pos, right, up, forward, fov) = camera.pose();
        CameraGpu {
            pos: pos.to_array(),
            _pad0: 0.0,
            right: right.to_array(),
            _pad1: 0.0,
            up: up.to_array(),
            _pad2: 0.0,
            forward: forward.to_array(),
            fov,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ViewportGpu {
    width: u32,
    height: u32,
    depth: u32,
    aspect: f32, // width / height — the ray generator's aspect ratio
}

impl From<&Viewport> for ViewportGpu {
    fn from(viewport: &Viewport) -> Self {
        ViewportGpu {
            width: viewport.width() as u32,
            height: viewport.height() as u32,
            depth: viewport.depth(),
            aspect: viewport.width() as f32 / viewport.height() as f32,
        }
    }
}

/// pos.xyz + uv.x, then normal.xyz + uv.y — the interleaved 32-byte vertex.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VertexGpu {
    pos_u: [f32; 4],
    nrm_v: [f32; 4],
}

impl From<&Vertex> for VertexGpu {
    fn from(v: &Vertex) -> Self {
        VertexGpu {
            pos_u: [v.pos.x, v.pos.y, v.pos.z, v.uv.x],
            nrm_v: [v.normal.x, v.normal.y, v.normal.z, v.uv.y],
        }
    }
}

/// Three global vertex indices + a global material index in the 4th lane.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TriGpu {
    v: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MaterialGpu {
    albedo: [f32; 3],
    metalness: f32,
    emissive: [f32; 3],
    roughness: f32,
    albedo_map: i32, // texture index, or -1 for none
    _pad: [i32; 3],
}

impl From<&Material> for MaterialGpu {
    fn from(m: &Material) -> Self {
        MaterialGpu {
            albedo: m.albedo.to_array(),
            metalness: m.metalness,
            emissive: m.emissive.to_array(),
            roughness: m.roughness,
            albedo_map: m.albedo_map.map_or(-1, |id| id.0 as i32),
            _pad: [0; 3],
        }
    }
}

/// Flat BVH node: leaf when `count > 0` (prims are `order[first..first+count]`),
/// else interior with children `first`/`second`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct NodeGpu {
    aabb_min: [f32; 3],
    first: u32,
    aabb_max: [f32; 3],
    count: u32,
    second: u32,
    _pad: [u32; 3],
}

/// Three 16-byte lanes: (pos, intensity), (color, cos_outer), (dir, cos_inner).
/// A point light is just a cone that always evaluates to 1 (see `Light::point`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LightGpu {
    pos: [f32; 3],
    intensity: f32,
    color: [f32; 3],
    cos_outer: f32,
    dir: [f32; 3],
    cos_inner: f32,
}

impl From<&Light> for LightGpu {
    fn from(l: &Light) -> Self {
        LightGpu {
            pos: l.pos.to_array(),
            intensity: l.intensity,
            color: l.color.to_array(),
            cos_outer: l.cos_outer,
            dir: l.dir.to_array(),
            cos_inner: l.cos_inner,
        }
    }
}

/// Where one texture's texels live in the shared `texels` pool.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TexDescGpu {
    offset: u32,
    width: u32,
    height: u32,
    _pad: u32,
}

/// Camera + viewport + sky, uploaded as one uniform each dispatch. `tile[0]` is
/// the first framebuffer row this dispatch covers (see the banded renderer).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Globals {
    pub camera: CameraGpu,
    pub viewport: ViewportGpu,
    pub sky_horizon: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub tile: [u32; 4],
}

/// The whole scene, flattened for upload. Built once per scene.
pub struct SceneGpu {
    pub vertices: Vec<VertexGpu>,
    pub tris: Vec<TriGpu>,
    pub materials: Vec<MaterialGpu>,
    pub nodes: Vec<NodeGpu>,
    pub order: Vec<u32>,
    pub lights: Vec<LightGpu>,
    pub texels: Vec<u32>,
    pub tex_descs: Vec<TexDescGpu>,
    pub sky_horizon: [f32; 4],
    pub sky_zenith: [f32; 4],
}

impl From<&Scene> for SceneGpu {
    fn from(scene: &Scene) -> Self {
        // Texture pool: pack every texel as 0x00RRGGBB, remember each map's span.
        let mut texels = Vec::new();
        let mut tex_descs = Vec::new();
        for tex in scene.textures().items() {
            let (width, height) = tex.dimensions();
            tex_descs.push(TexDescGpu {
                offset: texels.len() as u32,
                width: width as u32,
                height: height as u32,
                _pad: 0,
            });
            texels.extend(tex.pixels().iter().map(|&p| to_u32(p)));
        }

        // De-reference every mesh into global arrays, remapping each triangle's
        // local vertex/material slots to global indices. Bounds + centroids are
        // gathered alongside so we can rebuild one BVH over all triangles.
        let mut vertices = Vec::new();
        let mut tris = Vec::new();
        let mut materials = Vec::new();
        let mut bounds = Vec::new();
        let mut centroids = Vec::new();
        for mesh in scene.meshes() {
            let verts = mesh.vertices();
            let v_off = vertices.len() as u32;
            let m_off = materials.len() as u32;
            vertices.extend(verts.iter().map(VertexGpu::from));
            materials.extend(mesh.materials().iter().map(MaterialGpu::from));
            for tri in mesh.tris() {
                let a = verts[tri.v[0] as usize].pos;
                let b = verts[tri.v[1] as usize].pos;
                let c = verts[tri.v[2] as usize].pos;
                bounds.push(Aabb { min: a.min(b).min(c), max: a.max(b).max(c) });
                centroids.push((a + b + c) / 3.0);
                tris.push(TriGpu {
                    v: [
                        v_off + tri.v[0],
                        v_off + tri.v[1],
                        v_off + tri.v[2],
                        m_off + tri.material as u32,
                    ],
                });
            }
        }

        let bvh = Bvh::build(&bounds, &centroids);
        let nodes = bvh
            .nodes()
            .iter()
            .map(|n| NodeGpu {
                aabb_min: n.aabb.min.to_array(),
                first: n.first,
                aabb_max: n.aabb.max.to_array(),
                count: n.count,
                second: n.second,
                _pad: [0; 3],
            })
            .collect();
        let order = bvh.order().to_vec();

        let lights = scene.lights().iter().map(LightGpu::from).collect();
        let (horizon, zenith) = scene.sky_gradient();

        SceneGpu {
            vertices,
            tris,
            materials,
            nodes,
            order,
            lights,
            texels,
            tex_descs,
            sky_horizon: [horizon.x, horizon.y, horizon.z, 0.0],
            sky_zenith: [zenith.x, zenith.y, zenith.z, 0.0],
        }
    }
}

impl SceneGpu {
    /// Max BVH depth — the shader's traversal stack must be at least this deep.
    pub fn bvh_depth(&self) -> u32 {
        fn depth(nodes: &[NodeGpu], i: usize) -> u32 {
            let n = &nodes[i];
            if n.count > 0 {
                1
            } else {
                1 + depth(nodes, n.first as usize).max(depth(nodes, n.second as usize))
            }
        }
        if self.nodes.is_empty() { 0 } else { depth(&self.nodes, 0) }
    }
}
