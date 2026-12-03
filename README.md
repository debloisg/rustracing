# rustracing

A ray tracer in Rust, built to learn the language, with pragmatic objects as the design approach. The CPU version (`rustracing`, `rustracing_rayon`) was written 100% without AI. The v2 and GPU versions (`rustracing_v2`, `rustracing_v2_gpu`, wgpu) were not.

```
cargo run --release --bin rustracing_v2_gpu
```

The default scene loads `assets/Chicken_01.obj`, which is not included in this repository. Put any OBJ model at that path, or the programs and the OBJ parser test will fail to find it.
