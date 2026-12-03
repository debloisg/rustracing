//! GPU ray tracer: a wgpu compute pipeline running the v2 shading model in
//! WGSL. `Renderer` owns the device and the static per-scene buffers; each
//! frame it uploads the camera/viewport/sky uniform, dispatches one thread per
//! pixel, and reads the framebuffer back. `Viewport::present` then scales it
//! into the window — the same path the CPU renderer uses, so only `expose` is
//! replaced by the GPU.

pub mod scene;

use std::time::Instant;

use minifb::{Key, Window, WindowOptions};
use wgpu::util::DeviceExt;

use crate::controls::Controls;
use crate::v2::camera::{Camera, Cameraman};
use crate::v2::scene::Scene;
use crate::v2::viewport::Viewport;
use crate::v2::{flag_value, save_png, WIN_HEIGHT, WIN_WIDTH};
use scene::{Globals, SceneGpu};

/// Static scene storage buffers, in bind order (bindings 1..=8). The WGSL side
/// declares the same sequence.
const SCENE_BINDINGS: usize = 8;

/// Rows traced per dispatch. Each band is a separate submit so no single GPU job
/// runs long enough to trip the driver's watchdog — integrated GPUs share their
/// queue with the compositor, and a multi-second dispatch is reset as a hang.
const TILE_ROWS: u32 = 32;

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    scene_buffers: Vec<wgpu::Buffer>,
    globals: wgpu::Buffer,
    framebuffer: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    sky_horizon: [f32; 4],
    sky_zenith: [f32; 4],
}

impl Renderer {
    pub fn new(scene: &Scene, width: u32, height: u32) -> Renderer {
        pollster::block_on(Renderer::init(scene, width, height))
    }

    async fn init(scene: &Scene, width: u32, height: u32) -> Renderer {
        let t_merge = Instant::now();
        let gpu = SceneGpu::from(scene);
        eprintln!("[perf]   SceneGpu::from (merge + single BVH): {:.3?}", t_merge.elapsed());

        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("no suitable GPU adapter");
        let info = adapter.get_info();
        println!("gpu: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rustracing"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("failed to create GPU device");

        let scene_buffers = vec![
            storage_buffer(&device, "vertices", &gpu.vertices),
            storage_buffer(&device, "tris", &gpu.tris),
            storage_buffer(&device, "materials", &gpu.materials),
            storage_buffer(&device, "nodes", &gpu.nodes),
            storage_buffer(&device, "order", &gpu.order),
            storage_buffer(&device, "lights", &gpu.lights),
            storage_buffer(&device, "texels", &gpu.texels),
            storage_buffer(&device, "tex_descs", &gpu.tex_descs),
        ];
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (framebuffer, readback) = framebuffer(&device, width, height);

        let layout = bind_group_layout(&device);
        let bind_group = bind_group(&device, &layout, &globals, &scene_buffers, &framebuffer);

        let shader = device.create_shader_module(wgpu::include_wgsl!("raytrace.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raytrace"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("raytrace"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Renderer {
            device,
            queue,
            pipeline,
            layout,
            scene_buffers,
            globals,
            framebuffer,
            readback,
            bind_group,
            width,
            height,
            sky_horizon: gpu.sky_horizon,
            sky_zenith: gpu.sky_zenith,
        }
    }

    /// Trace one frame into `out` (resized to the viewport's pixel count), in
    /// row bands so a heavy scene can't hang the GPU (see `TILE_ROWS`).
    pub fn render(&mut self, camera: &Camera, viewport: &Viewport, out: &mut Vec<u32>) {
        let (w, h) = (viewport.width() as u32, viewport.height() as u32);
        if w != self.width || h != self.height {
            self.resize(w, h);
        }

        let base = Globals {
            camera: camera.into(),
            viewport: viewport.into(),
            sky_horizon: self.sky_horizon,
            sky_zenith: self.sky_zenith,
            tile: [0; 4],
        };

        let tile = std::env::var("RT_TILE").ok().and_then(|s| s.parse().ok()).unwrap_or(TILE_ROWS);
        let t_bands = Instant::now();
        let mut y0 = 0;
        while y0 < h {
            let rows = tile.min(h - y0);
            let globals = Globals { tile: [y0, 0, 0, 0], ..base };
            self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("raytrace") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raytrace"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), rows.div_ceil(8), 1);
            }
            self.queue.submit(Some(encoder.finish()));
            self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            y0 += rows;
        }
        eprintln!("[perf]   band loop (GPU compute, {} bands): {:.3?}", h.div_ceil(TILE_ROWS), t_bands.elapsed());

        let t_readback = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        encoder.copy_buffer_to_buffer(&self.framebuffer, 0, &self.readback, 0, self.readback.size());
        self.queue.submit(Some(encoder.finish()));

        out.resize((w * h) as usize, 0);
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        out.copy_from_slice(bytemuck::cast_slice(&slice.get_mapped_range().unwrap()));
        self.readback.unmap();
        eprintln!("[perf]   readback (copy+map+poll): {:.3?}", t_readback.elapsed());
    }

    fn resize(&mut self, width: u32, height: u32) {
        let (framebuffer, readback) = framebuffer(&self.device, width, height);
        self.framebuffer = framebuffer;
        self.readback = readback;
        self.width = width;
        self.height = height;
        self.bind_group =
            bind_group(&self.device, &self.layout, &self.globals, &self.scene_buffers, &self.framebuffer);
    }
}

/// A read-only storage buffer holding `data` (a single zeroed element when
/// empty, since wgpu forbids zero-sized bindings).
fn storage_buffer<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    let fallback = [T::zeroed()];
    let contents = if data.is_empty() { &fallback[..] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// The GPU-written framebuffer + its CPU-mappable readback twin.
fn framebuffer(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Buffer, wgpu::Buffer) {
    let size = (width as u64) * (height as u64) * 4;
    let framebuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("framebuffer"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    (framebuffer, readback)
}

fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform)];
    for i in 0..SCENE_BINDINGS as u32 {
        entries.push(buffer(i + 1, read_only));
    }
    entries.push(buffer(SCENE_BINDINGS as u32 + 1, wgpu::BufferBindingType::Storage { read_only: false }));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("raytrace"), entries: &entries })
}

fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    scene_buffers: &[wgpu::Buffer],
    framebuffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }];
    for (i, buf) in scene_buffers.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: buf.as_entire_binding() });
    }
    entries.push(wgpu::BindGroupEntry {
        binding: SCENE_BINDINGS as u32 + 1,
        resource: framebuffer.as_entire_binding(),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("raytrace"), layout, entries: &entries })
}

pub fn run() {
    let args: Vec<String> = std::env::args().collect();
    let bench = args.iter().any(|a| a == "--bench");
    let scene_name = flag_value(&args, "--scene").unwrap_or_else(|| "showcase".to_string());
    let img = flag_value(&args, "--img");

    let t_load = Instant::now();
    let scene = Scene::from_name(&scene_name).unwrap_or_else(|| {
        eprintln!(
            "unknown scene '{scene_name}'; available: {}. falling back to 'showcase'",
            Scene::NAMES.join(", ")
        );
        Scene::showcase()
    });
    eprintln!("[perf] scene load+per-mesh BVH: {:.3?}", t_load.elapsed());

    let mut camera = Camera::new();
    let cameraman = Cameraman::default();
    let mut viewport = Viewport::new(WIN_HEIGHT, WIN_WIDTH);
    // [perf] --depth N ablation: step the immutable viewport to depth N.
    if let Some(d) = flag_value(&args, "--depth").and_then(|s| s.parse::<i32>().ok()) {
        while (viewport.depth() as i32) < d { viewport = viewport.deeper(); }
        while (viewport.depth() as i32) > d { viewport = viewport.shallower(); }
        eprintln!("[perf] depth override = {}", viewport.depth());
    }
    let t_init = Instant::now();
    let mut renderer = Renderer::new(&scene, WIN_WIDTH as u32, WIN_HEIGHT as u32);
    eprintln!("[perf] renderer init (merge+BVH+upload): {:.3?}", t_init.elapsed());
    let mut render: Vec<u32> = Vec::new();

    let start = Instant::now();
    renderer.render(&camera, &viewport, &mut render);
    println!("rustracing v2 gpu [{scene_name}]: rendered in {:.3?}", start.elapsed());

    if let Some(path) = img {
        let shot = viewport.finer();
        let mut hi = Vec::new();
        renderer.render(&camera, &shot, &mut hi);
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

    let title = format!("rustracing v2 gpu — {scene_name}");
    let mut window = Window::new(&title, WIN_WIDTH, WIN_HEIGHT, WindowOptions::default())
        .unwrap_or_else(|e| panic!("{}", e));
    window.set_target_fps(60);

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
            println!("{}", viewport.status());
            dirty = true;
        }

        if dirty {
            renderer.render(&camera, &viewport, &mut render);
            viewport.present(&render, &mut window_buf, WIN_WIDTH, WIN_HEIGHT);
        }

        window.update_with_buffer(&window_buf, WIN_WIDTH, WIN_HEIGHT).unwrap();
    }
}
