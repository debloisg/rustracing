# rustracing

A ray tracer in Rust: CPU (`rustracing`, `rustracing_rayon`, `rustracing_v2`) and GPU (`rustracing_v2_gpu`, wgpu).

```
cargo run --release --bin rustracing_v2_gpu
```

The default scene loads `assets/Chicken_01.obj`, which is not included in this repository. Put any OBJ model at that path, or the programs and the OBJ parser test will fail to find it.
