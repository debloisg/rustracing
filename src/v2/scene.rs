//! The scene: a set of triangle meshes (each owning its BVH), the shared
//! texture pool, and lights. Built through the single `new` door. The tracer
//! (`color`) does the shading: textured/emissive diffuse + metalness-weighted
//! reflection, with point lights and shadow rays — the v1 model, extended to
//! the data-driven material.

use crate::v2::material::Material;
use crate::v2::math::{Ray, Vec3A};
use crate::v2::mesh::{Mesh, MeshHit};
use crate::v2::texture::{Texture, Textures};

pub struct Light {
    pub pos: Vec3A,
    pub dir: Vec3A, // aim (unit); unused by point lights
    pub color: Vec3A,
    pub intensity: f32,
    pub cos_inner: f32, // full intensity within this cone half-angle (cosine)
    pub cos_outer: f32, // falls to zero by here
}

impl Light {
    /// Omnidirectional point light. Encoded as a cone so wide it always
    /// evaluates to full intensity (`cos_outer = -2`, below any real cosine), so
    /// the spotlight math in `cone` needs no special case for point lights.
    pub fn point(pos: Vec3A, color: Vec3A, intensity: f32) -> Light {
        Light {
            pos,
            dir: Vec3A::NEG_Y,
            color,
            intensity,
            cos_inner: -1.0,
            cos_outer: -2.0,
        }
    }

    /// Spotlight aimed along `dir`: full intensity within `inner_deg` of the
    /// axis, smoothly to zero by `outer_deg`.
    pub fn spot(
        pos: Vec3A,
        dir: Vec3A,
        color: Vec3A,
        intensity: f32,
        inner_deg: f32,
        outer_deg: f32,
    ) -> Light {
        Light {
            pos,
            dir: dir.normalize_or_zero(),
            color,
            intensity,
            cos_inner: inner_deg.to_radians().cos(),
            cos_outer: outer_deg.to_radians().cos(),
        }
    }

    /// Cone attenuation for the light→surface unit direction `to_surface`:
    /// 1 inside the inner cone, ramping to 0 by the outer cone. For a point
    /// light this is always 1.
    pub fn cone(&self, to_surface: Vec3A) -> f32 {
        ((self.dir.dot(to_surface) - self.cos_outer) / (self.cos_inner - self.cos_outer)).clamp(0.0, 1.0)
    }
}

pub struct Scene {
    meshes: Vec<Mesh>,
    textures: Textures,
    lights: Vec<Light>,
    sky_horizon: Vec3A,
    sky_zenith: Vec3A,
}

impl Scene {
    /// The one entry door. Sky defaults to a daylight gradient; override with
    /// [`Scene::with_sky`].
    pub fn new(meshes: Vec<Mesh>, textures: Textures, lights: Vec<Light>) -> Scene {
        Scene {
            meshes,
            textures,
            lights,
            sky_horizon: Vec3A::new(0.3, 0.5, 0.8),
            sky_zenith: Vec3A::new(0.05, 0.1, 0.2),
        }
    }

    /// Return a copy with a different sky gradient (immutable-style override).
    pub fn with_sky(self, horizon: Vec3A, zenith: Vec3A) -> Scene {
        Scene {
            sky_horizon: horizon,
            sky_zenith: zenith,
            ..self
        }
    }

    pub const NAMES: &'static [&'static str] = &["showcase", "chicken", "bugatti"];

    pub fn from_name(name: &str) -> Option<Scene> {
        match name {
            "showcase" | "default" => Some(Scene::showcase()),
            "chicken" => Some(Scene::chicken()),
            "bugatti" => Some(Scene::bugatti()),
            _ => None,
        }
    }

    fn sky(&self, ray: &Ray) -> Vec3A {
        let t = 0.5 * (ray.dir.normalize_or_zero().y + 1.0);
        self.sky_horizon * (1.0 - t) + self.sky_zenith * t
    }

    // Contents exposed for flattening into the GPU scene (`SceneGpu`).
    pub(crate) fn meshes(&self) -> &[Mesh] {
        &self.meshes
    }

    pub(crate) fn lights(&self) -> &[Light] {
        &self.lights
    }

    pub(crate) fn textures(&self) -> &Textures {
        &self.textures
    }

    pub(crate) fn sky_gradient(&self) -> (Vec3A, Vec3A) {
        (self.sky_horizon, self.sky_zenith)
    }

    pub fn nearest_hit(&self, ray: &Ray) -> Option<MeshHit> {
        let mut best: Option<MeshHit> = None;
        for mesh in &self.meshes {
            if let Some(hit) = mesh.hit(ray)
                && best.as_ref().is_none_or(|b| hit.t < b.t)
            {
                best = Some(hit);
            }
        }
        best
    }

    pub fn obstructed(&self, ray: &Ray, dist: f32) -> bool {
        self.meshes
            .iter()
            .filter_map(|m| m.hit(ray))
            // Emissive surfaces (lamp globe, headlights) don't cast shadows —
            // otherwise a light enclosed in its own globe shadows everything.
            .any(|h| h.t < dist && h.material.emissive.length_squared() == 0.0)
    }

    pub fn color(&self, ray: &Ray, depth: u32) -> Vec3A {
        let Some(hit) = self.nearest_hit(ray) else {
            return self.sky(ray);
        };
        let m = hit.material;
        let albedo = match m.albedo_map {
            Some(id) => m.albedo * self.textures.sample(id, hit.uv),
            None => m.albedo,
        };

        let n = hit.normal;
        let surface = hit.point + n * 1e-3;
        let mut out = m.emissive;

        let diffuse_k = 1.0 - m.metalness;
        if diffuse_k > 0.0 {
            for light in &self.lights {
                let to_light = light.pos - hit.point;
                let d = to_light.length();
                let l = to_light / d;
                if self.obstructed(&Ray::new(surface, l), d) {
                    continue;
                }
                let ndl = n.dot(l).max(0.0);
                let spot = light.cone(-l); // -l = light→surface direction
                out += albedo * light.color * (light.intensity / (d * d) * ndl * diffuse_k * spot);
            }
        }

        if depth > 0 && m.metalness > 0.0 {
            let reflected = ray.dir - n * (2.0 * ray.dir.dot(n));
            let bounced = self.color(&Ray::new(surface, reflected), depth - 1);
            out += bounced * albedo * m.metalness;
        }

        out
    }

    // --- Demo scenes ---

    /// Everything the old scenes had, now as triangle meshes: a textured floor
    /// (checker → shows UV sampling), mirror + tinted-glossy spheres (reflection
    /// showcase), a matte box (the new 3D rectangle), plus colourful lights.
    pub fn showcase() -> Scene {
        let mut textures = Textures::new();
        let checker = textures.add(Texture::checker(
            Vec3A::new(0.9, 0.9, 0.9),
            Vec3A::new(0.15, 0.18, 0.25),
            10,
        ));

        let ring = [
            Vec3A::new(0.95, 0.15, 0.15),
            Vec3A::new(0.95, 0.65, 0.10),
            Vec3A::new(0.20, 0.85, 0.30),
            Vec3A::new(0.15, 0.70, 0.95),
            Vec3A::new(0.35, 0.35, 0.95),
            Vec3A::new(0.85, 0.20, 0.85),
        ];
        let mut meshes = vec![
            // Textured floor (bounded plane), centred under the arrangement.
            Mesh::quad(
                Vec3A::new(-30.0, -4.0, 6.0),
                Vec3A::new(60.0, 0.0, 0.0),
                Vec3A::new(0.0, 0.0, -60.0),
                Material::textured(checker, Vec3A::ONE),
            ),
            // Central mirror sphere.
            Mesh::sphere(Vec3A::new(0.0, -1.0, -24.0), 3.0, Material::metal(), 32, 48),
            // A matte box — the new 3D rectangle primitive.
            Mesh::cuboid(
                Vec3A::new(-2.5, -4.0, -13.0),
                Vec3A::new(1.5, -1.0, -10.0),
                Material::matte(Vec3A::new(0.9, 0.85, 0.2)),
            ),
        ];
        for (i, &color) in ring.iter().enumerate() {
            let theta = std::f32::consts::TAU * (i as f32 / ring.len() as f32);
            let (s, c) = theta.sin_cos();
            meshes.push(Mesh::sphere(
                Vec3A::new(c * 8.0, -2.0, -24.0 + s * 8.0),
                1.6,
                Material::glossy(color, 0.12),
                24,
                32,
            ));
        }

        let lights = vec![
            Light::point(Vec3A::new(0.0, 14.0, -18.0), Vec3A::ONE, 320.0),
            Light::point(Vec3A::new(-12.0, 6.0, -6.0), Vec3A::new(1.0, 0.4, 0.4), 180.0),
            Light::point(Vec3A::new(12.0, 6.0, -6.0), Vec3A::new(0.4, 0.6, 1.0), 180.0),
        ];
        Scene::new(meshes, textures, lights)
    }

    /// The Blender chicken, loaded from OBJ with its five `usemtl` submesh
    /// materials, on a mirror floor.
    pub fn chicken() -> Scene {
        let mut textures = Textures::new();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/Chicken_01.obj");
        let chicken = Mesh::from_obj(
            path,
            Vec3A::new(0.0, -2.0, -14.0),
            Vec3A::new(0.0, 60.0, 0.0),
            8.0,
            &mut textures,
        )
        .expect("chicken obj should load");

        let meshes = vec![
            Mesh::quad(
                Vec3A::new(-30.0, -5.0, 6.0),
                Vec3A::new(60.0, 0.0, 0.0),
                Vec3A::new(0.0, 0.0, -60.0),
                Material::metal_tinted(Vec3A::new(0.6, 0.6, 0.7)),
            ),
            chicken,
        ];
        let lights = vec![
            Light::point(Vec3A::new(2.0, 10.0, -6.0), Vec3A::ONE, 160.0),
            Light::point(Vec3A::new(-8.0, 6.0, -4.0), Vec3A::new(0.6, 0.7, 1.0), 90.0),
        ];
        Scene::new(meshes, textures, lights)
    }

    /// The Bugatti (studio backdrop/lights stripped) on a glossy checkered
    /// floor, lit almost entirely by a single Parisian floor lamp — a pole with
    /// a glowing globe on top — under a near-black sky. Its headlights are
    /// emissive so they read as switched on. A moody night scene.
    pub fn bugatti() -> Scene {
        let mut textures = Textures::new();
        let checker = textures.add(Texture::checker(
            Vec3A::new(0.8, 0.8, 0.82),
            Vec3A::new(0.06, 0.07, 0.10),
            20,
        ));

        // Car on the floor (wheels ≈ y=-4), headlights glowing.
        let car = Mesh::from_obj_filtered(
            "/var/home/debloisg/Downloads/6e48z1kc7r40-bugatti/bugatti/bugatti.obj",
            Vec3A::new(0.0, -2.4, -22.0),
            Vec3A::new(0.0, 120.0, 0.0),
            12.0,
            &mut textures,
            &["back_drop", "Studio_Lights", "None", "sun"],
            &[
                // Cool blue-white LED headlights (the lens is `glass_front`),
                // deep-red tail lights.
                ("headlight", Vec3A::new(1.6, 1.75, 2.1)),
                ("glass_front", Vec3A::new(1.7, 1.9, 2.6)),
                ("red_glass", Vec3A::new(2.2, 0.02, 0.01)),
            ],
        )
        .expect("bugatti obj should load");

        // Glossy checkered floor + a distant back wall (room for the "road").
        let mut meshes = vec![
            Mesh::quad(
                Vec3A::new(-40.0, -4.0, 12.0),
                Vec3A::new(80.0, 0.0, 0.0),
                Vec3A::new(0.0, 0.0, -78.0),
                Material::glossy_textured(checker, 0.4),
            ),
            Mesh::quad(
                Vec3A::new(-40.0, -4.0, -62.0),
                Vec3A::new(80.0, 0.0, 0.0),
                Vec3A::new(0.0, 40.0, 0.0),
                Material::glossy(Vec3A::new(0.16, 0.17, 0.2), 0.06),
            ),
        ];
        let mut lights: Vec<Light> = Vec::new();

        // A receding line of Parisian floor lamps — like a roadside. The near
        // one lights the car; the far one is dimmer with distance.
        floor_lamp(&mut meshes, &mut lights, Vec3A::new(-8.0, 6.4, -16.0), 420.0);
        floor_lamp(&mut meshes, &mut lights, Vec3A::new(-9.5, 6.4, -42.0), 320.0);

        // Headlights as spotlights, located from the actual glowing-lens
        // geometry (blue-dominant emissive) so they track the car's pose rather
        // than hardcoded coordinates. Aim = from the car centre out to the
        // headlights (the nose direction), tilted down toward the road.
        let car_center = Vec3A::new(0.0, -2.4, -22.0);
        if let Some(head) =
            car.material_centroid(|m| m.emissive.length_squared() > 0.0 && m.emissive.z > m.emissive.x)
        {
            let mut fwd = head - car_center;
            fwd.y = 0.0;
            let fwd = fwd.normalize_or_zero();
            let right = Vec3A::new(fwd.z, 0.0, -fwd.x); // horizontal, ⟂ to fwd
            let aim = (fwd - Vec3A::Y * 0.35).normalize();
            for s in [-1.0_f32, 1.0] {
                lights.push(Light::spot(
                    head + right * (s * 1.2) + fwd * 0.4,
                    aim,
                    Vec3A::new(0.85, 0.92, 1.2),
                    900.0,
                    16.0,
                    30.0,
                ));
            }
        }

        meshes.push(car);

        Scene::new(meshes, textures, lights)
            .with_sky(Vec3A::new(0.015, 0.018, 0.03), Vec3A::new(0.002, 0.003, 0.008))
    }
}

/// Build a Parisian floor lamp (base + pole + glowing globe) with its globe at
/// `globe`, plus a warm point light of `intensity` at the globe.
fn floor_lamp(meshes: &mut Vec<Mesh>, lights: &mut Vec<Light>, globe: Vec3A, intensity: f32) {
    let pole_mat = Material::glossy(Vec3A::new(0.15, 0.15, 0.17), 0.3);
    meshes.push(Mesh::cuboid(
        Vec3A::new(globe.x - 0.5, -4.0, globe.z - 0.5),
        Vec3A::new(globe.x + 0.5, -3.7, globe.z + 0.5),
        pole_mat,
    ));
    meshes.push(Mesh::cuboid(
        Vec3A::new(globe.x - 0.09, -3.7, globe.z - 0.09),
        Vec3A::new(globe.x + 0.09, globe.y - 0.4, globe.z + 0.09),
        pole_mat,
    ));
    meshes.push(Mesh::sphere(
        globe,
        0.55,
        Material::emissive(Vec3A::new(1.5, 1.15, 0.7)),
        20,
        28,
    ));
    lights.push(Light::point(globe, Vec3A::new(1.0, 0.8, 0.5), intensity));
}

