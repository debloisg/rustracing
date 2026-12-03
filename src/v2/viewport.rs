//! Immutable render settings + framebuffer scaling — the v2 port of v1's
//! `Viewport`. Holds the trace resolution (independent of the window) and the
//! reflection `depth`; each knob-turn yields a new value. `present` scales the
//! traced pixels into the window (box-average down = supersampling AA,
//! block-replicate up = fast coarse preview).

use rayon::prelude::*;

use crate::controls::Controls;
use crate::v2::camera::Camera;
use crate::v2::math::to_u32;
use crate::v2::scene::Scene;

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
        Viewport { height, width, depth: 4 }
    }

    pub fn pixels(&self) -> usize {
        self.width * self.height
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn height(&self) -> usize {
        self.height
    }

    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }

    pub fn status(&self) -> String {
        format!("depth {} · resolution {}×{}", self.depth, self.width, self.height)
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

    pub fn expose(&self, camera: &Camera, scene: &Scene, buffer: &mut [u32]) {
        let aspect = self.width as f32 / self.height as f32;
        buffer.par_chunks_mut(self.width).enumerate().for_each(|(i, row)| {
            let v = 0.5 - i as f32 / self.height as f32;
            for (j, pixel) in row.iter_mut().enumerate() {
                let u = j as f32 / self.width as f32 - 0.5;
                let ray = camera.ray(u, v, aspect);
                *pixel = to_u32(scene.color(&ray, self.depth));
            }
        });
    }

    /// Scale traced `src` (this resolution) into `dst` (the window).
    pub fn present(&self, src: &[u32], dst: &mut [u32], dst_w: usize, dst_h: usize) {
        for y in 0..dst_h {
            let sy0 = y * self.height / dst_h;
            let sy1 = ((y + 1) * self.height).div_ceil(dst_h).max(sy0 + 1);
            for x in 0..dst_w {
                let sx0 = x * self.width / dst_w;
                let sx1 = ((x + 1) * self.width).div_ceil(dst_w).max(sx0 + 1);
                let (mut r, mut g, mut b, mut n) = (0u32, 0u32, 0u32, 0u32);
                for sy in sy0..sy1 {
                    let base = sy * self.width;
                    for sx in sx0..sx1 {
                        let p = src[base + sx];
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
}
