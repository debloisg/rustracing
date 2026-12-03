//! Camera + Cameraman, ported to glam `Vec3A`. Same design as v1: the `Camera`
//! is an immutable value that answers rays and reorients by a raw angle; the
//! stateless `Cameraman` owns the turn/move rates and maps intent + `dt` into a
//! new camera. Input intent reuses the shared `crate::controls::Controls`.

use crate::controls::Controls;
use crate::v2::math::{Ray, Vec3A};

#[derive(Clone, Copy)]
pub struct Camera {
    pos: Vec3A,
    fov: f32,
    right: Vec3A,
    up: Vec3A,
    forward: Vec3A,
}

impl Default for Camera {
    fn default() -> Self {
        Camera::new()
    }
}

impl Camera {
    pub fn new() -> Camera {
        Camera {
            pos: Vec3A::ZERO,
            fov: 60.0,
            right: Vec3A::X,
            up: Vec3A::Y,
            forward: -Vec3A::Z,
        }
    }

    /// Position/orient the camera explicitly (looking toward `target`).
    pub fn look_at(pos: Vec3A, target: Vec3A, fov: f32) -> Camera {
        let forward = (target - pos).normalize();
        let right = forward.cross(Vec3A::Y).normalize();
        let up = right.cross(forward);
        Camera {
            pos,
            fov,
            right,
            up,
            forward,
        }
    }

    pub fn ray(&self, u: f32, v: f32, aspect_ratio: f32) -> Ray {
        let half_width = (self.fov / 2.0).to_radians().tan() * 2.0;
        let half_height = half_width / aspect_ratio;
        let dir = self.forward + self.right * (u * half_width) + self.up * (v * half_height);
        Ray::new(self.pos, dir)
    }

    /// Turn left/right about **world up** (Y), not the camera's own up — this is
    /// what keeps `right` horizontal so the horizon never rolls (FPS camera).
    /// Positive `rad` turns right.
    pub fn yawed(&self, rad: f32) -> Camera {
        let (s, c) = rad.sin_cos();
        let ry = |v: Vec3A| Vec3A::new(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
        let forward = ry(self.forward);
        let right = ry(self.right);
        Camera {
            forward,
            right,
            up: right.cross(forward),
            ..*self
        }
    }

    pub fn pitched(&self, rad: f32) -> Camera {
        let (s, c) = rad.sin_cos();
        Camera {
            forward: self.forward * c + self.up * s,
            up: self.up * c - self.forward * s,
            ..*self
        }
    }

    pub fn dollied(&self, fwd: f32, strafe: f32, lift: f32) -> Camera {
        Camera {
            pos: self.pos + self.forward * fwd + self.right * strafe + self.up * lift,
            ..*self
        }
    }

    /// Pose (pos, right, up, forward, fov) — read by the GPU camera conversion.
    pub(crate) fn pose(&self) -> (Vec3A, Vec3A, Vec3A, Vec3A, f32) {
        (self.pos, self.right, self.up, self.forward, self.fov)
    }
}

/// The stateless operator. Owns the movement policy; takes a camera, returns the
/// moved one.
pub struct Cameraman {
    pub turn: f32,  // rad/s
    pub speed: f32, // units/s
}

impl Default for Cameraman {
    fn default() -> Self {
        Cameraman { turn: 1.5, speed: 8.0 }
    }
}

impl Cameraman {
    pub fn operate(&self, cam: &Camera, c: &Controls, dt: f32) -> Camera {
        cam.yawed(c.yaw * self.turn * dt)
            .pitched(c.pitch * self.turn * dt)
            .dollied(
                c.forward * self.speed * dt,
                c.strafe * self.speed * dt,
                c.lift * self.speed * dt,
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn positive_yaw_turns_right() {
        // forward -Z, a quarter turn right → +X.
        let cam = Camera::new().yawed(FRAC_PI_2);
        assert!((cam.forward.x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn stays_level_under_any_yaw_pitch_mix() {
        // FPS invariant: `right` stays horizontal (no roll) no matter how yaw
        // and pitch are combined.
        let mut cam = Camera::new();
        for i in 0..64 {
            cam = cam.yawed(0.3).pitched(if i % 2 == 0 { 0.25 } else { -0.2 });
            assert!(cam.right.y.abs() < 1e-5, "roll leaked: right.y = {}", cam.right.y);
        }
    }
}
