use rayon::prelude::*;

use crate::v1::common::{Ray, Vec3};
use crate::controls::Controls;
use crate::v1::scene::Scene;

/// An immutable render setting: how many pixels the image is traced at
/// (`width`×`height`, independent of the window) and how many reflection
/// bounces (`depth`). Every knob-turn yields a new Viewport; the loop threads
/// it just like the Camera. `present` scales the traced pixels into whatever
/// window size is on screen.
#[derive(Clone, Copy)]
pub struct Viewport {
    height: usize,
    width: usize,
    depth: u32,
}

impl Viewport {
    const MAX_DEPTH: u32 = 16;
    const MIN_RES: usize = 32;
    const MAX_RES: usize = 2000;

    pub fn new(height: usize, width: usize) -> Viewport {
        Viewport {
            height,
            width,
            depth: 3,
        }
    }

    pub fn pixels(&self) -> usize {
        self.width * self.height
    }

    pub fn status(&self) -> String {
        format!(
            "depth {} · resolution {}×{}",
            self.depth, self.width, self.height
        )
    }

    pub fn deeper(&self) -> Viewport {
        Viewport {
            depth: (self.depth + 1).min(Self::MAX_DEPTH),
            ..*self
        }
    }

    pub fn shallower(&self) -> Viewport {
        Viewport {
            depth: self.depth.saturating_sub(1),
            ..*self
        }
    }

    pub fn finer(&self) -> Viewport {
        Viewport {
            width: (self.width * 2).min(Self::MAX_RES),
            height: (self.height * 2).min(Self::MAX_RES),
            ..*self
        }
    }

    pub fn coarser(&self) -> Viewport {
        Viewport {
            width: (self.width / 2).max(Self::MIN_RES),
            height: (self.height / 2).max(Self::MIN_RES),
            ..*self
        }
    }

    /// Apply the discrete settings intent (the `[` `]` / resolution keys).
    /// Symmetric to `Cameraman::operate`: intent in, a new value out; the step
    /// sizes and clamps are the Viewport's own policy.
    pub fn reconfigured(&self, c: &Controls) -> Viewport {
        let v = match c.depth.cmp(&0) {
            std::cmp::Ordering::Greater => self.deeper(),
            std::cmp::Ordering::Less => self.shallower(),
            std::cmp::Ordering::Equal => *self,
        };
        match c.resolution.cmp(&0) {
            std::cmp::Ordering::Greater => v.finer(),
            std::cmp::Ordering::Less => v.coarser(),
            std::cmp::Ordering::Equal => v,
        }
    }

    /// Scale the traced `src` (this viewport's resolution) into `dst` (the
    /// window). Coarser than the window → each dst pixel copies its nearest
    /// src pixel (blocky, fast preview). Finer → each dst pixel box-averages
    /// its src footprint (real supersampling anti-aliasing).
    pub fn present(&self, src: &[u32], dst: &mut [u32], dst_w: usize, dst_h: usize) {
        for y in 0..dst_h {
            let sy0 = y * self.height / dst_h;
            let sy1 = ((y + 1) * self.height).div_ceil(dst_h).max(sy0 + 1);
            for x in 0..dst_w {
                let sx0 = x * self.width / dst_w;
                let sx1 = ((x + 1) * self.width).div_ceil(dst_w).max(sx0 + 1);

                let (mut r, mut g, mut b, mut n) = (0u32, 0u32, 0u32, 0u32);
                for sy in sy0..sy1 {
                    let row = sy * self.width;
                    for sx in sx0..sx1 {
                        let p = src[row + sx];
                        r += (p >> 16) & 0xff;
                        g += (p >> 8) & 0xff;
                        b += p & 0xff;
                        n += 1;
                    }
                }
                dst[y * dst_w + x] = ((r / n) << 16) | ((g / n) << 8) | (b / n);
            }
        }
    }

    pub fn expose_par(&self, camera: &Camera, scene: &Scene, buffer: &mut [u32]) {
        let aspect_ratio = self.width as f32 / self.height as f32;

        buffer
            .par_chunks_mut(self.width)
            .enumerate()
            .for_each(|(i, row)| {
                let v = 0.5 - i as f32 / self.height as f32;

                for (j, pixel) in row.iter_mut().enumerate() {
                    let u = j as f32 / self.width as f32 - 0.5;
                    let ray = camera.ray(u, v, aspect_ratio);
                    *pixel = scene.color(&ray, self.depth).as_color().as_u32();
                }
            });
    }

    pub fn expose(&self, camera: &Camera, scene: &Scene, buffer: &mut [u32]) {
        for i in 0..self.height {
            for j in 0..self.width {
                let v = 0.5 - i as f32 / self.height as f32;
                let u = j as f32 / self.width as f32 - 0.5;
                let aspect_ratio = self.width as f32 / self.height as f32;
                let ray = camera.ray(u, v, aspect_ratio);
                let color = scene.color(&ray, self.depth);
                buffer[i * self.width + j] = color.as_color().as_u32();
            }
        }
    }

    // pub fn expose_gpu(&self, camera: &CameraGPU, scene: &SceneGPU, buffer: &mut [u32]) {
    //     let vp = ViewportGpu::from(self);
    // }
}

#[derive(Clone, Copy)]
pub struct Camera {
    pos: Vec3,
    fov: f32,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
}

impl Default for Camera {
    fn default() -> Self {
        Self::new()
    }
}

impl Camera {
    pub fn new() -> Camera {
        Camera {
            pos: Vec3(0.0, 0.0, 0.0),
            fov: 60.0,
            right: Vec3(1.0, 0.0, 0.0),
            forward: Vec3(0.0, 0.0, -1.0),
            up: Vec3(0.0, 1.0, 0.0),
        }
    }

    pub fn ray(&self, u: f32, v: f32, aspect_ratio: f32) -> Ray {
        let half_width = (self.fov / 2.0).to_radians().tan() * 2.0;
        let half_height = half_width / aspect_ratio;

        let direction = self.forward + self.right * u * half_width + self.up * v * half_height;

        Ray {
            pos: Vec3(self.pos.0, self.pos.1, self.pos.2),
            dir: direction,
        }
    }

    // --- Geometric primitives: pure reorientation/translation by a raw amount.
    // No notion of keys, time, or speed — those belong to the Cameraman.
    // Rotations keep the basis orthonormal (they turn vectors within a plane),
    // so repeated calls don't accumulate skew.

    /// Turn left/right by `rad`, rotating `forward`/`right` about `up`.
    pub fn yawed(&self, rad: f32) -> Camera {
        let (s, c) = rad.sin_cos();
        Camera {
            forward: self.forward * c + self.right * s,
            right: self.right * c - self.forward * s,
            ..*self
        }
    }

    /// Look up/down by `rad`, rotating `forward`/`up` about `right`.
    pub fn pitched(&self, rad: f32) -> Camera {
        let (s, c) = rad.sin_cos();
        Camera {
            forward: self.forward * c + self.up * s,
            up: self.up * c - self.forward * s,
            ..*self
        }
    }

    /// Slide along the camera's own basis: `fwd` ahead, `strafe` right, `lift` up.
    pub fn dollied(&self, fwd: f32, strafe: f32, lift: f32) -> Camera {
        Camera {
            pos: self.pos + self.forward * fwd + self.right * strafe + self.up * lift,
            ..*self
        }
    }
}

/// The operator. Stateless: holds only its own style (turn/move rates), takes a
/// camera and hands back the moved one. Owns the `TURN`/`SPEED` policy so the
/// render loop never sees it. Swap this out (or make it a trait) for orbit /
/// rail / free-fly styles.
pub struct Cameraman {
    pub turn: f32,  // radians per second
    pub speed: f32, // world units per second
}

impl Default for Cameraman {
    fn default() -> Self {
        Cameraman {
            turn: 1.5,
            speed: 8.0,
        }
    }
}

impl Cameraman {
    /// Interpret one frame of `controls` over `dt` seconds into camera motion.
    /// Intent (`controls`) and elapsed time (`dt`) come in; rates are ours.
    pub fn operate(&self, cam: &Camera, controls: &Controls, dt: f32) -> Camera {
        cam.yawed(controls.yaw * self.turn * dt)
            .pitched(controls.pitch * self.turn * dt)
            .dollied(
                controls.forward * self.speed * dt,
                controls.strafe * self.speed * dt,
                controls.lift * self.speed * dt,
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5 && (a.2 - b.2).abs() < 1e-5
    }

    fn orthonormal(c: &Camera) -> bool {
        let unit = |v: Vec3| (v.norm() - 1.0).abs() < 1e-5;
        unit(c.right)
            && unit(c.up)
            && unit(c.forward)
            && c.right.dot(c.up).abs() < 1e-5
            && c.right.dot(c.forward).abs() < 1e-5
            && c.up.dot(c.forward).abs() < 1e-5
    }

    #[test]
    fn positive_yaw_turns_right() {
        // forward starts at -z, right at +x; a quarter turn right points along +x.
        let c = Camera::new().yawed(FRAC_PI_2);
        assert!(close(c.forward, Vec3(1.0, 0.0, 0.0)));
    }

    #[test]
    fn positive_pitch_looks_up() {
        let c = Camera::new().pitched(FRAC_PI_2);
        assert!(close(c.forward, Vec3(0.0, 1.0, 0.0)));
    }

    #[test]
    fn dolly_moves_along_own_basis() {
        let c = Camera::new().dollied(2.0, 0.0, 0.0); // forward is -z
        assert!(close(c.pos, Vec3(0.0, 0.0, -2.0)));
    }

    #[test]
    fn rotations_stay_orthonormal() {
        // Repeated mixed rotation must not accumulate skew or scale.
        let mut c = Camera::new();
        for _ in 0..100 {
            c = c.yawed(0.3).pitched(-0.2);
        }
        assert!(orthonormal(&c));
    }

    #[test]
    fn operate_maps_intent_to_motion() {
        let man = Cameraman {
            turn: 1.0,
            speed: 1.0,
        };
        let controls = Controls {
            forward: 0.0,
            strafe: 0.0,
            lift: 0.0,
            yaw: 1.0,
            pitch: 0.0,
            depth: 0,
            resolution: 0,
        };
        let moved = man.operate(&Camera::new(), &controls, FRAC_PI_2);
        assert!(close(moved.forward, Vec3(1.0, 0.0, 0.0))); // yaw · 1 · (π/2) = quarter turn right
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CameraGPU {
    pos: [f32; 3],
    _pad0: f32,
    right: [f32; 3],
    _pad1: f32,
    up: [f32; 3],
    _pad2: f32,
    forward: [f32; 3],
    fov: f32, // slots into the 4th lane of the forward vec4
}

impl From<&Camera> for CameraGPU {
    fn from(value: &Camera) -> Self {
        Self {
            pos: value.pos.to_array(),
            right: value.right.to_array(),
            up: value.up.to_array(),
            forward: value.forward.to_array(),
            fov: value.fov,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ViewportGpu {
    height: u32,
    width: u32,
    depth: u32,
    aspect: f32,
}

impl From<&Viewport> for ViewportGpu {
    fn from(value: &Viewport) -> Self {
        Self {
            height: value.height as u32,
            width: value.width as u32,
            depth: value.depth,
            aspect: value.height as f32 / value.width as f32,
        }
    }
}
