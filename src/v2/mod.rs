//! Ray tracer v2: triangles only, glam SIMD math, data-driven materials +
//! textures, per-mesh flat BVH. Its own binary (`rustracing_v2`).

pub mod bvh;
pub mod camera;
pub mod gpu;
pub mod material;
pub mod math;
pub mod mesh;
pub mod parser;
pub mod scene;
pub mod texture;
pub mod viewport;

use std::time::Instant;

use minifb::{Key, Window, WindowOptions};

use crate::controls::Controls;
use camera::{Camera, Cameraman};
use scene::Scene;
use viewport::Viewport;

pub const WIN_WIDTH: usize = 1280;
pub const WIN_HEIGHT: usize = 720;

/// Value of `--flag <v>` or `--flag=<v>`.
pub(crate) fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let eq = format!("{flag}=");
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if let Some(val) = arg.strip_prefix(eq.as_str()) {
            return Some(val.to_string());
        }
        if arg == flag {
            return it.next().cloned();
        }
    }
    None
}

/// Save an `0x00RRGGBB` buffer as a PNG (via the `image` crate).
pub(crate) fn save_png(path: &str, buf: &[u32], w: usize, h: usize) {
    let mut img = image::RgbImage::new(w as u32, h as u32);
    for (i, px) in buf.iter().enumerate() {
        img.put_pixel(
            (i % w) as u32,
            (i / w) as u32,
            image::Rgb([(px >> 16) as u8, (px >> 8) as u8, *px as u8]),
        );
    }
    match img.save(path) {
        Ok(()) => println!("wrote {path}"),
        Err(e) => eprintln!("failed to write {path}: {e}"),
    }
}

pub fn run() {
    let args: Vec<String> = std::env::args().collect();
    let bench = args.iter().any(|a| a == "--bench");
    let scene_name = flag_value(&args, "--scene").unwrap_or_else(|| "showcase".to_string());
    let img = flag_value(&args, "--img");

    let scene = Scene::from_name(&scene_name).unwrap_or_else(|| {
        eprintln!(
            "unknown scene '{scene_name}'; available: {}. falling back to 'showcase'",
            Scene::NAMES.join(", ")
        );
        Scene::showcase()
    });

    let mut camera = Camera::new();
    let cameraman = Cameraman::default();
    let mut viewport = Viewport::new(WIN_HEIGHT, WIN_WIDTH);
    let mut render: Vec<u32> = vec![0; viewport.pixels()];

    let start = Instant::now();
    viewport.expose(&camera, &scene, &mut render);
    println!(
        "rustracing v2 [{scene_name}]: rendered in {:.3?}",
        start.elapsed()
    );

    if let Some(path) = img {
        // Supersample for a cleaner still, scale into the window size, save.
        let shot = viewport.finer();
        let mut hi = vec![0u32; shot.pixels()];
        shot.expose(&camera, &scene, &mut hi);
        let mut window_buf = vec![0u32; WIN_WIDTH * WIN_HEIGHT];
        shot.present(&hi, &mut window_buf, WIN_WIDTH, WIN_HEIGHT);
        save_png(&path, &window_buf, WIN_WIDTH, WIN_HEIGHT);
        return;
    }

    if bench {
        return;
    }

    let mut window_buf: Vec<u32> = vec![0; WIN_WIDTH * WIN_HEIGHT];
    viewport.present(&render, &mut window_buf, WIN_WIDTH, WIN_HEIGHT);

    let title = format!("rustracing v2 — {scene_name}");
    let mut window = Window::new(&title, WIN_WIDTH, WIN_HEIGHT, WindowOptions::default())
        .unwrap_or_else(|e| panic!("{}", e));
    window.set_target_fps(20);

    let mut last = Instant::now();
    while window.is_open() && !window.is_key_down(Key::Escape) {
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32();
        last = now;

        let controls = Controls::poll(&window);
        let mut dirty = false;

        if !controls.idle() {
            camera = cameraman.operate(&camera, &controls, dt);
            dirty = true;
        }
        if controls.adjusts() {
            viewport = viewport.reconfigured(&controls);
            render.resize(viewport.pixels(), 0);
            println!("{}", viewport.status());
            dirty = true;
        }

        if dirty {
            viewport.expose(&camera, &scene, &mut render);
            viewport.present(&render, &mut window_buf, WIN_WIDTH, WIN_HEIGHT);
        }

        window
            .update_with_buffer(&window_buf, WIN_WIDTH, WIN_HEIGHT)
            .unwrap();
    }
}
