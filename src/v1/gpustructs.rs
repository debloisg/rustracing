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
    aspect: f32,
    _pad3: [f32; 2],
}
