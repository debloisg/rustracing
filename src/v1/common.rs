use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy)]
pub struct Vec3(pub f32, pub f32, pub f32);

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, other: Vec3) -> Vec3 {
        Vec3(self.0 + other.0, self.1 + other.1, self.2 + other.2)
    }
}

impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, other: Vec3) -> Vec3 {
        Vec3(self.0 - other.0, self.1 - other.1, self.2 - other.2)
    }
}
impl Mul<Vec3> for Vec3 {
    type Output = Vec3;
    fn mul(self, other: Vec3) -> Vec3 {
        Vec3(self.0 * other.0, self.1 * other.1, self.2 * other.2)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, other: f32) -> Vec3 {
        Vec3(self.0 * other, self.1 * other, self.2 * other)
    }
}

impl Vec3 {
    pub fn dot(self, other: Vec3) -> f32 {
        self.0 * other.0 + self.1 * other.1 + self.2 * other.2
    }

    pub fn norm(self) -> f32 {
        self.dot(self).sqrt()
    }

    pub fn reflect(self, normal: Vec3) -> Vec3 {
        self - normal * self.dot(normal) * 2.0
    }

    pub fn cross(self, other: Vec3) -> Vec3 {
        Vec3(
            self.1 * other.2 - self.2 * other.1,
            self.2 * other.0 - self.0 * other.2,
            self.0 * other.1 - self.1 * other.0,
        )
    }

    pub fn as_u32(self) -> u32 {
        let r = self.0 as u32;
        let g = self.1 as u32;
        let b = self.2 as u32;

        (r << 16) | (g << 8) | b
    }

    pub fn as_color(self) -> Self {
        Self(
            (self.0 * 255.0).clamp(0.0, 255.0),
            (self.1 * 255.0).clamp(0.0, 255.0),
            (self.2 * 255.0).clamp(0.0, 255.0),
        )
    }

    pub fn to_array(self) -> [f32; 3] {
        [self.0, self.1, self.2]
    }
}

pub struct Ray {
    pub pos: Vec3,
    pub dir: Vec3,
}

#[derive(Clone, Copy)]
// row-major: self.0[row][col]; transforms as M . column_vector.
pub struct Mat4([[f32; 4]; 4]);

impl Mat4 {
    pub fn identity() -> Mat4 {
        Mat4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    pub fn translation(t: Vec3) -> Mat4 {
        // Translation lives in the 4th column; a point's implicit w=1 picks it up.
        Mat4([
            [1.0, 0.0, 0.0, t.0],
            [0.0, 1.0, 0.0, t.1],
            [0.0, 0.0, 1.0, t.2],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    pub fn scale(s: f32) -> Mat4 {
        Mat4([
            [s, 0.0, 0.0, 0.0],
            [0.0, s, 0.0, 0.0],
            [0.0, 0.0, s, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    pub fn rotation_x(angle: f32) -> Mat4 {
        let (s, c) = angle.sin_cos();
        Mat4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    pub fn rotation_y(angle: f32) -> Mat4 {
        let (s, c) = angle.sin_cos();
        Mat4([
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    pub fn rotation_z(angle: f32) -> Mat4 {
        let (s, c) = angle.sin_cos();
        Mat4([
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Euler angles in radians, applied X, then Y, then Z.
    pub fn from_euler(rot: Vec3) -> Mat4 {
        Mat4::rotation_z(rot.2) * Mat4::rotation_y(rot.1) * Mat4::rotation_x(rot.0)
    }

    /// Model matrix: scale, then rotate, then translate.
    pub fn from_trs(translation: Vec3, rotation: Vec3, scale: f32) -> Mat4 {
        Mat4::translation(translation) * Mat4::from_euler(rotation) * Mat4::scale(scale)
    }

    /// Transform a position (implicit w = 1, so translation applies).
    pub fn mul_point(&self, p: Vec3) -> Vec3 {
        let m = &self.0;
        Vec3(
            m[0][0] * p.0 + m[0][1] * p.1 + m[0][2] * p.2 + m[0][3],
            m[1][0] * p.0 + m[1][1] * p.1 + m[1][2] * p.2 + m[1][3],
            m[2][0] * p.0 + m[2][1] * p.1 + m[2][2] * p.2 + m[2][3],
        )
    }

    /// Transform a direction (implicit w = 0, so translation is ignored).
    pub fn mul_dir(&self, v: Vec3) -> Vec3 {
        let m = &self.0;
        Vec3(
            m[0][0] * v.0 + m[0][1] * v.1 + m[0][2] * v.2,
            m[1][0] * v.0 + m[1][1] * v.1 + m[1][2] * v.2,
            m[2][0] * v.0 + m[2][1] * v.1 + m[2][2] * v.2,
        )
    }
}

impl Mul for Mat4 {
    type Output = Mat4;
    fn mul(self, rhs: Mat4) -> Mat4 {
        let mut out = [[0.0; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.0[r][k] * rhs.0[k][c];
                }
                out[r][c] = sum;
            }
        }
        Mat4(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn approx(a: Vec3, b: Vec3) -> bool {
        (a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5 && (a.2 - b.2).abs() < 1e-5
    }

    #[test]
    fn identity_is_a_no_op() {
        let p = Vec3(1.0, 2.0, 3.0);
        assert!(approx(Mat4::identity().mul_point(p), p));
    }

    #[test]
    fn translation_moves_points_but_not_directions() {
        let t = Mat4::translation(Vec3(1.0, 2.0, 3.0));
        assert!(approx(
            t.mul_point(Vec3(0.0, 0.0, 0.0)),
            Vec3(1.0, 2.0, 3.0)
        ));
        // a direction has w = 0, so translation must not affect it
        assert!(approx(t.mul_dir(Vec3(1.0, 0.0, 0.0)), Vec3(1.0, 0.0, 0.0)));
    }

    #[test]
    fn uniform_scale() {
        let s = Mat4::scale(2.0);
        assert!(approx(
            s.mul_point(Vec3(1.0, -1.0, 0.5)),
            Vec3(2.0, -2.0, 1.0)
        ));
    }

    #[test]
    fn rotation_z_quarter_turn_sends_x_to_y() {
        let r = Mat4::rotation_z(FRAC_PI_2);
        assert!(approx(
            r.mul_point(Vec3(1.0, 0.0, 0.0)),
            Vec3(0.0, 1.0, 0.0)
        ));
    }

    #[test]
    fn trs_scales_then_rotates_then_translates() {
        // scale x2, no rotation, translate by (10,0,0): p -> p*2 + (10,0,0)
        let m = Mat4::from_trs(Vec3(10.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), 2.0);
        assert!(approx(
            m.mul_point(Vec3(1.0, 1.0, 1.0)),
            Vec3(12.0, 2.0, 2.0)
        ));
    }

    fn approx_scalar(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn cross_is_right_handed_and_perpendicular() {
        // Right-handed basis pins the sign convention: x cross y = z.
        let x = Vec3(1.0, 0.0, 0.0);
        let y = Vec3(0.0, 1.0, 0.0);
        assert!(approx(x.cross(y), Vec3(0.0, 0.0, 1.0)));

        // a cross b is perpendicular to both -> its dot with each is 0.
        // (uses dot to check cross: if either is wrong, this breaks)
        let a = Vec3(1.0, 2.0, 3.0);
        let b = Vec3(-4.0, 5.0, 6.0);
        let n = a.cross(b);
        assert!(approx_scalar(n.dot(a), 0.0));
        assert!(approx_scalar(n.dot(b), 0.0));
    }

    #[test]
    fn lagrange_identity_links_dot_and_cross() {
        // |a x b|^2 == |a|^2 |b|^2 - (a . b)^2  -- ties both operations together.
        let a = Vec3(1.0, 2.0, 3.0);
        let b = Vec3(-4.0, 5.0, 6.0);
        let cross_sq = a.cross(b).dot(a.cross(b));
        let rhs = a.dot(a) * b.dot(b) - a.dot(b).powi(2);
        assert!(approx_scalar(cross_sq, rhs));
    }
}
