//! A single data-driven material (the "principled"/metallic-roughness model).
//!
//! Not an enum of shading models and not a trait object — one `Copy` struct of
//! parameters plus optional texture handles. Infinite material variety comes
//! from the *data* (parameter values + which textures), while the code stays
//! closed, monomorphic, and GPU-uploadable. See the materials discussion.

use crate::v2::math::Vec3A;
use crate::v2::texture::TextureId;

#[derive(Clone, Copy)]
pub struct Material {
    /// Base colour. Multiplied by `albedo_map` when present.
    pub albedo: Vec3A,
    pub albedo_map: Option<TextureId>,
    /// 0 = dielectric (diffuse), 1 = mirror. Drives the reflection weight.
    pub metalness: f32,
    /// Reserved for a future glossy lobe; unused by the current shader.
    pub roughness: f32,
    /// Self-emission (lights, glowing surfaces).
    pub emissive: Vec3A,
}

impl Material {
    fn base(albedo: Vec3A) -> Material {
        Material {
            albedo,
            albedo_map: None,
            metalness: 0.0,
            roughness: 1.0,
            emissive: Vec3A::ZERO,
        }
    }

    /// Pure diffuse.
    pub fn matte(albedo: Vec3A) -> Material {
        Material::base(albedo)
    }

    /// Perfect white mirror (v1 `Metal`).
    pub fn metal() -> Material {
        Material {
            metalness: 1.0,
            roughness: 0.0,
            ..Material::base(Vec3A::ONE)
        }
    }

    /// Colour-tinted mirror.
    pub fn metal_tinted(albedo: Vec3A) -> Material {
        Material {
            metalness: 1.0,
            roughness: 0.0,
            ..Material::base(albedo)
        }
    }

    /// Partial mirror — `reflectivity` in 0..1 (v1 `Glossy`).
    pub fn glossy(albedo: Vec3A, reflectivity: f32) -> Material {
        Material {
            metalness: reflectivity.clamp(0.0, 1.0),
            ..Material::base(albedo)
        }
    }

    /// Textured diffuse: albedo comes from a texture, tinted by `base`.
    pub fn textured(map: TextureId, base: Vec3A) -> Material {
        Material {
            albedo: base,
            albedo_map: Some(map),
            ..Material::base(base)
        }
    }

    /// Textured *and* reflective — e.g. a polished checkered floor.
    pub fn glossy_textured(map: TextureId, reflectivity: f32) -> Material {
        Material {
            albedo: Vec3A::ONE,
            albedo_map: Some(map),
            metalness: reflectivity.clamp(0.0, 1.0),
            ..Material::base(Vec3A::ONE)
        }
    }

    /// A light-emitting surface (a lamp globe, glowing headlights). It shows its
    /// `color` regardless of scene lighting. Note: the tracer has no global
    /// illumination, so an emissive surface *looks* lit but doesn't itself cast
    /// light — pair it with a `Light` when you want it to illuminate the scene.
    pub fn emissive(color: Vec3A) -> Material {
        Material {
            emissive: color,
            ..Material::base(Vec3A::ZERO)
        }
    }
}
