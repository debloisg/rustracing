//! Math foundation for v2. We lean on `glam` — its `Vec3A`/`Vec4`/`Mat4` are
//! `f32x4` SIMD-backed and battle-tested — instead of the hand-rolled `Vec3`/
//! `Mat4` in `common.rs`. `Vec3A` is the 16-byte SIMD vector; we use it for all
//! geometry (positions, normals, directions, colours) and `Vec2` for UVs.

pub use glam::{EulerRot, Mat4, Quat, Vec2, Vec3, Vec3A};

/// A ray with its per-component inverse direction precomputed (the slab test in
/// `Aabb::hit` needs it every node, so we pay the reciprocal once).
#[derive(Clone, Copy)]
pub struct Ray {
    pub origin: Vec3A,
    pub dir: Vec3A,
    pub inv_dir: Vec3A,
}

impl Ray {
    pub fn new(origin: Vec3A, dir: Vec3A) -> Ray {
        Ray {
            origin,
            dir,
            inv_dir: dir.recip(),
        }
    }

    pub fn at(&self, t: f32) -> Vec3A {
        self.origin + self.dir * t
    }
}

/// Axis-aligned bounding box. `EMPTY` is the identity for `union` (inverted
/// bounds), so folding boxes/points into it Just Works.
#[derive(Clone, Copy)]
pub struct Aabb {
    pub min: Vec3A,
    pub max: Vec3A,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3A::splat(f32::INFINITY),
        max: Vec3A::splat(f32::NEG_INFINITY),
    };

    pub fn union(self, other: Aabb) -> Aabb {
        Aabb {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn union_point(self, p: Vec3A) -> Aabb {
        Aabb {
            min: self.min.min(p),
            max: self.max.max(p),
        }
    }

    pub fn centroid(&self) -> Vec3A {
        (self.min + self.max) * 0.5
    }

    pub fn longest_axis(&self) -> usize {
        let d = self.max - self.min;
        if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        }
    }

    /// Slab test. Returns the near intersection `t` (may be negative if the ray
    /// starts inside) when the ray meets the box, else `None`.
    pub fn hit(&self, ray: &Ray) -> Option<f32> {
        let t0 = (self.min - ray.origin) * ray.inv_dir;
        let t1 = (self.max - ray.origin) * ray.inv_dir;
        let t_near = t0.min(t1).max_element();
        let t_far = t0.max(t1).min_element();
        if t_near <= t_far && t_far >= 0.0 {
            Some(t_near)
        } else {
            None
        }
    }
}

/// Component of a `Vec3A` by axis index (glam vectors aren't `Index<usize>`).
#[inline]
pub fn axis(v: Vec3A, i: usize) -> f32 {
    match i {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Pack a linear RGB colour (0..1 per channel) into `0x00RRGGBB` for the window.
pub fn to_u32(c: Vec3A) -> u32 {
    let r = (c.x.clamp(0.0, 1.0) * 255.0) as u32;
    let g = (c.y.clamp(0.0, 1.0) * 255.0) as u32;
    let b = (c.z.clamp(0.0, 1.0) * 255.0) as u32;
    (r << 16) | (g << 8) | b
}
