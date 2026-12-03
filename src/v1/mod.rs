//! Ray tracer v1: trait-object primitives (`Sphere`/`Plane`/`Polygon`), the
//! hand-rolled `Vec3`/`Mat4` math, linear scene traversal. Its own binaries
//! (`rustracing`, `rustracing_rayon`). See `v2` for the glam/BVH/mesh rewrite.

pub mod common;
pub mod gpustructs;
pub mod objects;
pub mod objparse;
pub mod scene;
pub mod viewport;

use minifb::{Key, Window, WindowOptions};
use std::time::Instant;

use crate::controls::Controls;
use scene::Scene;
use viewport::{Camera, Cameraman, Viewport};

pub const WIN_WIDTH: usize = 1000;
pub const WIN_HEIGHT: usize = 1000;

/// Shared entry point for both v1 binaries. Renders with `expose`, then either
/// exits (--bench) or displays the result in a window.
///
/// CLI: `--scene <name>` (or `--scene=<name>`) picks the scene; defaults to
/// `default`. `--bench` renders and exits without opening a window.
pub fn run(name: &str, expose: fn(&Viewport, &Camera, &Scene, &mut [u32])) {
    let args: Vec<String> = std::env::args().collect();
    let bench = args.iter().any(|arg| arg == "--bench");
    let scene_name = scene_arg(&args).unwrap_or_else(|| "default".to_string());

    let scene = Scene::from_name(&scene_name).unwrap_or_else(|| {
        eprintln!(
            "unknown scene '{scene_name}'; available: {}. falling back to 'default'",
            Scene::NAMES.join(", ")
        );
        Scene::default_scene()
    });

    // The loop owns the evolving state; Cameraman/Viewport are threaded values.
    let mut camera = Camera::new();
    let cameraman = Cameraman::default();
    let mut viewport = Viewport::new(WIN_HEIGHT, WIN_WIDTH);

    // Two buffers: `render` is sized to the viewport's resolution (where rays
    // are cast); `window_buf` is the fixed window that `present` scales into.
    let mut render: Vec<u32> = vec![0; viewport.pixels()];

    let start = Instant::now();
    expose(&viewport, &camera, &scene, &mut render);
    println!("{name} [{scene_name}]: rendered in {:.3?}", start.elapsed());

    if bench {
        return;
    }

    let mut window_buf: Vec<u32> = vec![0; WIN_WIDTH * WIN_HEIGHT];
    viewport.present(&render, &mut window_buf, WIN_WIDTH, WIN_HEIGHT);

    let title = format!("{name} — {scene_name}");
    let mut window = Window::new(&title, WIN_WIDTH, WIN_HEIGHT, WindowOptions::default())
        .unwrap_or_else(|e| panic!("{}", e));
    window.set_target_fps(20);

    let mut last = Instant::now();

    while window.is_open() && !window.is_key_down(Key::Escape) {
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32(); // seconds since last frame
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
            expose(&viewport, &camera, &scene, &mut render); // retrace only on change
            viewport.present(&render, &mut window_buf, WIN_WIDTH, WIN_HEIGHT);
        }

        window
            .update_with_buffer(&window_buf, WIN_WIDTH, WIN_HEIGHT)
            .unwrap();
    }
}

/// Extract the value of `--scene <name>` or `--scene=<name>` from `args`.
fn scene_arg(args: &[String]) -> Option<String> {
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if let Some(val) = arg.strip_prefix("--scene=") {
            return Some(val.to_string());
        }
        if arg == "--scene" {
            return it.next().cloned();
        }
    }
    None
}
