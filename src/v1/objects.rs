use crate::v1::common::{Mat4, Ray, Vec3};
use crate::v1::objparse::ParsedObj;

pub struct Hit<'a> {
    pub point: Vec3,
    pub distance: f32,
    pub normal: Vec3,
    pub material: &'a dyn Material,
}

pub trait Hittable: Sync + Send {
    /// Returns the nearest intersection with `ray`, if any.
    /// Guarantee: any returned Hit has distance > 1e-3 (in front of the ray origin).
    fn hit(&self, ray: &Ray) -> Option<Hit<'_>>;
}

pub struct Sphere<Mat> {
    pub pos: Vec3,
    pub radius: f32,
    pub material: Mat,
}

impl<Mat: Material> Hittable for Sphere<Mat> {
    fn hit(&self, ray: &Ray) -> Option<Hit<'_>> {
        let oc = ray.pos - self.pos;
        let c = oc.dot(oc) - self.radius.powi(2);
        let a = ray.dir.dot(ray.dir);
        let b = oc.dot(ray.dir) * 2.0;

        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 1e-3 {
            return None;
        }
        let sqrt_d = discriminant.sqrt();

        let mut t = (-b - sqrt_d) / (2.0 * a);
        if t < 1e-3 {
            t = (-b + sqrt_d) / (2.0 * a);

            if t < 1e-3 {
                return None;
            }
        }

        let point = ray.pos + ray.dir * t;
        Some(Hit {
            point,
            distance: t,
            normal: (point - self.pos) * (1.0 / self.radius),
            material: &self.material,
        })
    }
}

pub struct Plane<Mat> {
    pub pos: Vec3,
    pub normal: Vec3,
    pub material: Mat,
}

impl<Mat: Material> Hittable for Plane<Mat> {
    fn hit(&self, ray: &Ray) -> Option<Hit<'_>> {
        let denom = self.normal.dot(ray.dir);
        if denom.abs() < 1e-3 {
            return None;
        }

        let t = self.normal.dot(self.pos - ray.pos) / denom;
        if t < 1e-3 {
            return None;
        }

        let point = ray.pos + ray.dir * t;

        Some(Hit {
            point,
            distance: t,
            normal: self.normal,
            material: &self.material,
        })
    }
}

#[derive(Debug)]
pub enum TriangleError {
    Degenerate,
}

impl std::fmt::Display for TriangleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TriangleError::Degenerate => {
                write!(
                    f,
                    "degenerate triangle: vertices are collinear or coincident"
                )
            }
        }
    }
}

#[derive(Debug)]
pub enum PolygonError {
    Degenerate,
    // Vertices size does not match Indices
}
impl std::fmt::Display for PolygonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PolygonError::Degenerate => {
                write!(
                    f,
                    "degenerate triangle: vertices are collinear or coincident"
                )
            }
        }
    }
}

impl std::error::Error for TriangleError {}
impl std::error::Error for PolygonError {}

pub struct Triangle<Mat> {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    material: Mat,
}

impl<Mat: Material> Triangle<Mat> {
    pub fn new(a: Vec3, b: Vec3, c: Vec3, material: Mat) -> Result<Self, TriangleError> {
        if (b - a).cross(c - a).norm() < 1e-6 {
            return Err(TriangleError::Degenerate);
        }
        Ok(Triangle { a, b, c, material })
    }
}

impl<Mat: Material> Hittable for Triangle<Mat> {
    fn hit(&self, ray: &Ray) -> Option<Hit<'_>> {
        let normal = (self.b - self.a).cross(self.c - self.a);

        let denom = normal.dot(ray.dir);
        if denom.abs() < 1e-3 {
            return None;
        }
        let t = normal.dot(self.a - ray.pos) / denom;
        if t < 1e-3 {
            return None;
        }
        let point = ray.pos + ray.dir * t;

        let s1 = normal.dot((self.b - self.a).cross(point - self.a)) < 0.0;
        let s2 = normal.dot((self.c - self.b).cross(point - self.b)) < 0.0;
        let s3 = normal.dot((self.a - self.c).cross(point - self.c)) < 0.0;
        if s1 != s2 || s2 != s3 {
            return None;
        }

        Some(Hit {
            point,
            distance: t,
            normal: normal * (1.0 / normal.norm()),
            material: &self.material,
        })
    }
}

#[derive(Clone, Copy)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn from_points(points: &[Vec3]) -> Aabb {
        let mut min = Vec3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut max = Vec3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for p in points {
            min = Vec3(min.0.min(p.0), min.1.min(p.1), min.2.min(p.2));
            max = Vec3(max.0.max(p.0), max.1.max(p.1), max.2.max(p.2));
        }
        Aabb { min, max }
    }

    pub fn hit(&self, ray: &Ray) -> bool {
        let mut t_enter = f32::NEG_INFINITY;
        let mut t_exit = f32::INFINITY;

        let axes = [
            (ray.pos.0, ray.dir.0, self.min.0, self.max.0),
            (ray.pos.1, ray.dir.1, self.min.1, self.max.1),
            (ray.pos.2, ray.dir.2, self.min.2, self.max.2),
        ];
        for (origin, dir, lo, hi) in axes {
            let inv_d = 1.0 / dir;
            let mut t0 = (lo - origin) * inv_d;
            let mut t1 = (hi - origin) * inv_d;
            if inv_d < 0.0 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_enter = t_enter.max(t0);
            t_exit = t_exit.min(t1);
            if t_exit < t_enter {
                return false;
            }
        }
        t_exit >= 0.0
    }
}

pub struct Polygon<Mat> {
    vertices: Vec<Vec3>,
    indices: Vec<[u16; 3]>,
    bounds: Aabb,
    material: Mat,
}

impl<Mat: Material> Polygon<Mat> {
    pub fn new(
        vertices: Vec<Vec3>,
        indices: Vec<[u16; 3]>,
        material: Mat,
    ) -> Result<Self, PolygonError> {
        let bounds = Aabb::from_points(&vertices);
        Ok(Polygon {
            vertices,
            indices,
            bounds,
            material,
        })
    }

    pub fn from_obj_parse(
        obj: &ParsedObj,
        material: Mat,
        position: Vec3,
        rotation: Vec3,
        scale: f32,
    ) -> Result<Self, PolygonError> {
        let bounds = Aabb::from_points(&obj.vertices);
        let center = (bounds.min + bounds.max) * 0.5;
        let span = bounds.max - bounds.min;
        // Fit the largest extent to `scale`.
        let fit = scale / span.0.max(span.1).max(span.2);

        // `rotation` is supplied in degrees; Mat4 works in radians.
        let rotation = Vec3(
            rotation.0.to_radians(),
            rotation.1.to_radians(),
            rotation.2.to_radians(),
        );

        // Center on the origin, then scale, rotate, and move to `position` —
        // all in one matrix, so rotation happens about the mesh's own center.
        let transform = Mat4::from_trs(position, rotation, fit) * Mat4::translation(center * -1.0);

        let vertices = obj
            .vertices
            .iter()
            .map(|v| transform.mul_point(*v))
            .collect();
        Polygon::new(vertices, obj.triangles.clone(), material)
    }

    pub fn from_obj_file(
        path: &str,
        material: Mat,
        position: Vec3,
        rotation: Vec3,
        scale: f32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let obj = ParsedObj::from_path(path)?;
        Ok(Self::from_obj_parse(&obj, material, position, rotation, scale)?)
    }

    pub fn disco_ball(center: Vec3, radius: f32, material: Mat) -> Self {
        const STACKS: usize = 16;
        const SLICES: usize = 24;

        let mut vertices = Vec::with_capacity((STACKS + 1) * (SLICES + 1));
        for stack in 0..=STACKS {
            let phi =
                std::f32::consts::PI * (stack as f32 / STACKS as f32) - std::f32::consts::FRAC_PI_2;
            let (sin_phi, cos_phi) = phi.sin_cos();
            for slice in 0..=SLICES {
                let theta = std::f32::consts::TAU * (slice as f32 / SLICES as f32);
                let (sin_theta, cos_theta) = theta.sin_cos();
                let dir = Vec3(cos_phi * cos_theta, sin_phi, cos_phi * sin_theta);
                vertices.push(center + dir * radius);
            }
        }

        let row = SLICES + 1;
        let mut indices = Vec::with_capacity(STACKS * SLICES * 2);
        for stack in 0..STACKS {
            for slice in 0..SLICES {
                let tl = (stack * row + slice) as u16;
                let tr = (stack * row + slice + 1) as u16;
                let bl = ((stack + 1) * row + slice) as u16;
                let br = ((stack + 1) * row + slice + 1) as u16;
                indices.push([tl, bl, tr]);
                indices.push([tr, bl, br]);
            }
        }

        let bounds = Aabb::from_points(&vertices);
        Polygon {
            vertices,
            indices,
            bounds,
            material,
        }
    }
}

impl<Mat: Material> Hittable for Polygon<Mat> {
    fn hit(&self, ray: &Ray) -> Option<Hit<'_>> {
        if !self.bounds.hit(ray) {
            return None;
        }

        let mut nearest: Option<Hit> = None;

        for &[i, j, k] in &self.indices {
            let a = self.vertices[i as usize];
            let b = self.vertices[j as usize];
            let c = self.vertices[k as usize];
            let normal = (b - a).cross(c - a);

            let denom = normal.dot(ray.dir);
            if denom.abs() < 1e-3 {
                continue;
            }
            let t = normal.dot(a - ray.pos) / denom;
            if t < 1e-3 {
                continue;
            }

            if let Some(best) = &nearest
                && t >= best.distance
            {
                continue;
            }

            let point = ray.pos + ray.dir * t;

            let s1 = normal.dot((b - a).cross(point - a)) < 0.0;
            let s2 = normal.dot((c - b).cross(point - b)) < 0.0;
            let s3 = normal.dot((a - c).cross(point - c)) < 0.0;
            if s1 != s2 || s2 != s3 {
                continue;
            }

            nearest = Some(Hit {
                point,
                distance: t,
                normal: normal * (1.0 / normal.norm()),
                material: &self.material,
            });
        }

        nearest
    }
}

pub struct Light {
    pub pos: Vec3,
    pub color: Vec3,
    pub intensity: f32, // final color = color * (1 - min(intensity, distance) / intensity
}

pub struct Metal {}

pub struct Matte {
    pub color: Vec3,
}

pub struct Glossy {
    pub reflectivity: f32,
    pub color: Vec3,
}

pub trait Material: Sync + Send {
    fn scatter(&self, ray_in: &Ray, hit: &Hit) -> Option<(Ray, Vec3)>;

    fn respond_to_light(&self, dir_to_light: Vec3, hit: &Hit) -> Vec3;

    fn responds_to_light(&self) -> bool {
        true
    }
}

impl Material for Metal {
    fn scatter(&self, ray_in: &Ray, hit: &Hit) -> Option<(Ray, Vec3)> {
        let bounce = ray_in.dir.reflect(hit.normal);

        Some((
            Ray {
                pos: hit.point + hit.normal * 1e-3,
                dir: bounce,
            },
            Vec3(1.0, 1.0, 1.0),
        ))
    }

    fn respond_to_light(&self, _dir_to_light: Vec3, _hit: &Hit) -> Vec3 {
        Vec3(0.0, 0.0, 0.0)
    }

    fn responds_to_light(&self) -> bool {
        false
    }
}

impl Material for Matte {
    fn scatter(&self, _ray_in: &Ray, _hit: &Hit) -> Option<(Ray, Vec3)> {
        None
    }

    fn respond_to_light(&self, dir_to_light: Vec3, hit: &Hit) -> Vec3 {
        let n_dot_l = hit.normal.dot(dir_to_light).max(0.0);
        self.color * n_dot_l
    }
}

impl Material for Glossy {
    fn scatter(&self, ray_in: &Ray, hit: &Hit) -> Option<(Ray, Vec3)> {
        let bounce = ray_in.dir.reflect(hit.normal);

        Some((
            Ray {
                pos: hit.point + hit.normal * 1e-3,
                dir: bounce,
            },
            self.color,
        ))
    }

    fn respond_to_light(&self, dir_to_light: Vec3, hit: &Hit) -> Vec3 {
        let n_dot_l = hit.normal.dot(dir_to_light).max(0.0);
        self.color * n_dot_l * (1.0 - self.reflectivity)
    }
}
