//! Textures and the shared texture pool.
//!
//! A `Material` never owns pixel data — textures are big and shared, so the
//! material holds a `TextureId` (an index into `Textures`). That index is the
//! deliberately-chosen relocatable pointer: it survives cloning and would
//! survive a GPU upload, unlike a `&` (self-referential) or `Arc` (not
//! uploadable). See the material/texture discussion.

use crate::v2::math::{Vec2, Vec3A};

/// Handle into a `Textures` pool. `Copy`, cheap, relocatable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TextureId(pub usize);

/// Linear-RGB image data.
pub struct Texture {
    width: usize,
    height: usize,
    pixels: Vec<Vec3A>,
}

impl Texture {
    /// Load an image file (PNG/JPEG) into linear RGB.
    pub fn from_file(path: &str) -> Result<Texture, image::ImageError> {
        let img = image::open(path)?.to_rgb8();
        let (w, h) = img.dimensions();
        let pixels = img
            .pixels()
            .map(|p| Vec3A::new(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0))
            .collect();
        Ok(Texture {
            width: w as usize,
            height: h as usize,
            pixels,
        })
    }

    /// A procedural checkerboard — handy for showing UV mapping without an
    /// asset on disk.
    pub fn checker(a: Vec3A, b: Vec3A, squares: usize) -> Texture {
        let n = squares.max(1);
        let mut pixels = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                pixels.push(if (x + y) % 2 == 0 { a } else { b });
            }
        }
        Texture {
            width: n,
            height: n,
            pixels,
        }
    }

    // Raw image, exposed so the GPU scene can pack the texel pool.
    pub(crate) fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub(crate) fn pixels(&self) -> &[Vec3A] {
        &self.pixels
    }

    /// Nearest-neighbour sample with wrap-around addressing. UV origin
    /// bottom-left (OBJ convention), so V is flipped.
    pub fn sample(&self, uv: Vec2) -> Vec3A {
        let wrap = |c: f32| c - c.floor(); // into [0,1)
        let u = wrap(uv.x);
        let v = wrap(1.0 - uv.y);
        let x = ((u * self.width as f32) as usize).min(self.width - 1);
        let y = ((v * self.height as f32) as usize).min(self.height - 1);
        self.pixels[y * self.width + x]
    }
}

/// The shared pool. Built up during scene assembly (the one mutation window),
/// then read-only while rendering.
pub struct Textures {
    items: Vec<Texture>,
}

impl Default for Textures {
    fn default() -> Self {
        Textures::new()
    }
}

impl Textures {
    pub fn new() -> Textures {
        Textures { items: Vec::new() }
    }

    /// Register a texture and hand back its relocatable handle.
    pub fn add(&mut self, texture: Texture) -> TextureId {
        self.items.push(texture);
        TextureId(self.items.len() - 1)
    }

    pub fn sample(&self, id: TextureId, uv: Vec2) -> Vec3A {
        self.items[id.0].sample(uv)
    }

    pub(crate) fn items(&self) -> &[Texture] {
        &self.items
    }
}
