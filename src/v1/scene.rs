use crate::v1::common::{Ray, Vec3};
use crate::v1::objects::{Glossy, Hit, Hittable, Light, Matte, Metal, Plane, Polygon, Sphere};

pub struct Scene {
    objects: Vec<Box<dyn Hittable>>,
    lights: Vec<Light>,
}
impl Default for Scene {
    fn default() -> Self {
        Self::default_scene()
    }
}

impl Scene {
    /// The one entry door for building a Scene. Every factory (`default_scene`,
    /// `mirror_hall`, …) funnels through here, so one-time setup that must stay
    /// in sync with `objects` — e.g. building an acceleration structure (BVH) —
    /// has a single home and cannot be bypassed.
    pub fn new(objects: Vec<Box<dyn Hittable>>, lights: Vec<Light>) -> Scene {
        Scene { objects, lights }
    }

    /// The default demo scene: mirror/glossy spheres, a disco ball, a chicken.
    pub fn default_scene() -> Scene {
        let objects: Vec<Box<dyn Hittable>> = vec![
                Box::new(Sphere {
                    pos: Vec3(0.0, 0.0, -25.0),
                    radius: 4.0,
                    material: Metal {},
                }),
                Box::new(Sphere {
                    pos: Vec3(4.0, -6.0, -19.0),
                    radius: 3.0,
                    material: Glossy {
                        reflectivity: 0.01,
                        color: Vec3(1.0, 1.0, 1.0),
                    },
                }),
                Box::new(Sphere {
                    pos: Vec3(-2.0, -3.0, -5.0),
                    radius: 1.0,
                    material: Matte {
                        color: Vec3(0.5, 1.0, 0.0),
                    },
                }),
                Box::new(Plane {
                    pos: Vec3(0.0, 0.0, -30.0),
                    normal: Vec3(0.0, 0.0, 1.0),
                    material: Matte {
                        color: Vec3(1.0, 1.0, 1.0),
                    },
                }),
                Box::new(Plane {
                    pos: Vec3(0.0, -5.0, 0.0),
                    normal: Vec3(0.0, 1.0, 0.0),
                    material: Matte {
                        color: Vec3(1.0, 0.5, 0.5),
                    },
                }),
                Box::new(Polygon::disco_ball(Vec3(-4.0, 3.0, -20.0), 3.0, Metal {})),
                Box::new(
                    Polygon::from_obj_file(
                        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/Chicken_01.obj"),
                        // Matte {
                        //     color: Vec3(0.85, 0.7, 0.3),
                        // },
                        // Metal {},
                        Glossy {
                            reflectivity: 0.01,
                            color: Vec3(1.0, 1.0, 1.0),
                        },
                        Vec3(0.0, -2.0, -14.0),
                        Vec3(0.0, 60.0, 0.0), // rotation in degrees — none by default
                        6.0,
                    )
                    .expect("chicken obj should load"),
                ),
        ];

        let lights = vec![
                Light {
                    pos: Vec3(2.0, 10.0, -10.0),
                    intensity: 100.0,
                    color: Vec3(1.0, 1.0, 1.0),
                },
                Light {
                    pos: Vec3(10.0, 2.0, 2.0),
                    intensity: 120.0,
                    color: Vec3(0.0, 0.0, 1.0),
                },
                Light {
                    pos: Vec3(-10.0, 20.0, -29.0),
                    intensity: 40.0,
                    color: Vec3(1.0, 0.0, 0.0),
                },
                Light {
                    pos: Vec3(0.0, 20.0, -29.0),
                    intensity: 30.0,
                    color: Vec3(0.0, 1.0, 0.0),
                },
                Light {
                    pos: Vec3(10.0, 20.0, -29.0),
                    intensity: 20.0,
                    color: Vec3(0.0, 0.0, 1.0),
                },
        ];

        Scene::new(objects, lights)
    }

    /// A reflection showcase. A perfect mirror floor doubles everything against
    /// the sky, a mirror back wall throws a second copy into the distance, and a
    /// big central mirror sphere sits in a ring of colour-tinted glossy spheres —
    /// so it reflects each of their hues at once. A faceted disco ball overhead
    /// splinters the whole arrangement into facets.
    ///
    /// Deliberately open (no side walls): with only 3 reflection bounces, an
    /// enclosed mirror box traps rays into blackness, so every mirror here has a
    /// short path to the bright sky or a lit sphere.
    pub fn mirror_hall() -> Scene {
        // Ring of vivid glossy spheres around the centrepiece. Low reflectivity
        // keeps them strongly mirror-like while still showing their own colour.
        let ring_colors = [
            Vec3(0.95, 0.15, 0.15), // red
            Vec3(0.95, 0.65, 0.10), // amber
            Vec3(0.20, 0.85, 0.30), // green
            Vec3(0.15, 0.70, 0.95), // cyan
            Vec3(0.35, 0.35, 0.95), // blue
            Vec3(0.85, 0.20, 0.85), // magenta
        ];
        let mut objects: Vec<Box<dyn Hittable>> = vec![
            // Mirror floor.
            Box::new(Plane {
                pos: Vec3(0.0, -4.0, 0.0),
                normal: Vec3(0.0, 1.0, 0.0),
                material: Metal {},
            }),
            // Mirror back wall — a far echo of the scene.
            Box::new(Plane {
                pos: Vec3(0.0, 0.0, -46.0),
                normal: Vec3(0.0, 0.0, 1.0),
                material: Metal {},
            }),
            // Central perfect-mirror sphere.
            Box::new(Sphere {
                pos: Vec3(0.0, -1.0, -24.0),
                radius: 3.0,
                material: Metal {},
            }),
            // Faceted metal ball overhead.
            Box::new(Polygon::disco_ball(Vec3(0.0, 5.0, -26.0), 3.0, Metal {})),
        ];

        let count = ring_colors.len();
        for (i, &color) in ring_colors.iter().enumerate() {
            let theta = std::f32::consts::TAU * (i as f32 / count as f32);
            let (s, c) = theta.sin_cos();
            objects.push(Box::new(Sphere {
                pos: Vec3(c * 8.0, -2.0, -24.0 + s * 8.0),
                radius: 1.6,
                material: Glossy {
                    reflectivity: 0.12,
                    color,
                },
            }));
        }

        Scene::new(
            objects,
            vec![
                Light {
                    pos: Vec3(0.0, 14.0, -18.0),
                    intensity: 320.0,
                    color: Vec3(1.0, 1.0, 1.0),
                },
                Light {
                    pos: Vec3(-12.0, 6.0, -6.0),
                    intensity: 180.0,
                    color: Vec3(1.0, 0.4, 0.4),
                },
                Light {
                    pos: Vec3(12.0, 6.0, -6.0),
                    intensity: 180.0,
                    color: Vec3(0.4, 0.6, 1.0),
                },
                Light {
                    pos: Vec3(0.0, 6.0, -34.0),
                    intensity: 160.0,
                    color: Vec3(0.6, 1.0, 0.6),
                },
            ],
        )
    }

    /// Look up a scene by CLI name. Unknown names return `None`.
    pub fn from_name(name: &str) -> Option<Scene> {
        match name {
            "default" | "chickens" => Some(Scene::default_scene()),
            "mirrors" | "hall" => Some(Scene::mirror_hall()),
            _ => None,
        }
    }

    /// Canonical selectable scene names, for `--scene` help text.
    pub const NAMES: &'static [&'static str] = &["default", "mirrors"];

    fn sky(&self, ray: &Ray) -> Vec3 {
        let t = 0.5 * (ray.dir.1 + 1.0);
        let horizon = Vec3(0.3, 0.5, 0.8); // muted steel blue
        let zenith = Vec3(0.05, 0.1, 0.2); // deep navy
        horizon * (1.0 - t) + zenith * t
    }

    pub fn nearest_hit(&self, ray: &Ray) -> Option<Hit<'_>> {
        // 1. Start with infinity to easily find the minimum distance
        let mut closest_obj_distance: f32 = f32::INFINITY;

        // 2. Store the actual Hit struct, not a reference
        let mut closest_hit: Option<Hit> = None;

        for obj in &self.objects {
            if let Some(hit) = obj.hit(ray) {
                // Check if the hit is in front of the camera AND closer than previous hits
                if hit.distance < closest_obj_distance {
                    closest_obj_distance = hit.distance;

                    // Move the hit into our Option
                    closest_hit = Some(hit);
                }
            }
        }
        closest_hit
    }

    pub fn obstructed(&self, ray: &Ray, dist: f32) -> bool {
        for obj in &self.objects {
            if let Some(hit) = obj.hit(ray)
                && hit.distance < dist
            {
                return true;
            }
        }
        false
    }

    pub fn color(&self, ray: &Ray, max_depth: u32) -> Vec3 {
        let Some(hit) = self.nearest_hit(ray) else {
            return self.sky(ray);
        };

        let hit_nudge = hit.point + hit.normal * 1e-3;

        let mut final_light_emitted = Vec3(0.0, 0.0, 0.0);

        if hit.material.responds_to_light() {
            let mut direct_light_color = Vec3(0.0, 0.0, 0.0);

            for light in &self.lights {
                let vec_to_light = light.pos - hit.point;
                let d = vec_to_light.norm();
                let dir_to_light = vec_to_light * (1.0 / d);

                if self.obstructed(
                    &Ray {
                        pos: hit_nudge,
                        dir: dir_to_light,
                    },
                    d,
                ) {
                    continue;
                }
                let material_contrib = hit.material.respond_to_light(dir_to_light, &hit);

                let emitted_light = material_contrib * light.color * (light.intensity / (d * d));
                direct_light_color = direct_light_color + emitted_light
            }
            final_light_emitted = final_light_emitted + direct_light_color
        }

        if max_depth > 0
            && let Some((bounce, tint)) = hit.material.scatter(ray, &hit)
        {
            let bounced_color = self.color(
                &Ray {
                    pos: hit_nudge,
                    dir: bounce.dir,
                },
                max_depth - 1,
            );

            final_light_emitted = final_light_emitted + bounced_color * tint;
        }

        final_light_emitted
    }
}
