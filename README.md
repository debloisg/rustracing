# rustracing

A ray tracer in Rust, built to learn the language, with pragmatic objects as the design approach. The CPU version (`rustracing`, `rustracing_rayon`) was written 100% without AI. The v2 and GPU versions (`rustracing_v2`, `rustracing_v2_gpu`, wgpu) were not.

```
cargo run --release --bin rustracing_v2_gpu
```

The default scene loads `assets/Chicken_01.obj`, which is not included in this repository. Put any OBJ model at that path, or the programs and the OBJ parser test will fail to find it.

## The objects of the CPU version

Each object owns one question and answers it by returning a new value. Nothing is mutated: moving the camera or changing a setting produces a new `Camera` or `Viewport`.

```mermaid
flowchart TD
    Controls["<b>Controls</b><br/>What does the player want this frame?"]
    Cameraman["<b>Cameraman</b><br/>How should the camera move?"]
    Camera["<b>Camera</b><br/>Which way does the ray of this pixel go?"]
    Viewport["<b>Viewport</b><br/>How many pixels and how many bounces?"]
    Scene["<b>Scene</b><br/>What color does this ray see?"]
    Hittable["<b>Hittable</b><br/>Sphere, Plane, Triangle, Polygon<br/>Does this ray touch you, and where?"]
    Aabb["<b>Aabb</b><br/>Can the ray touch anything in this box?"]
    ParsedObj["<b>ParsedObj</b><br/>Which triangles are in this OBJ file?"]
    Material["<b>Material</b><br/>Metal, Matte, Glossy<br/>How do you bounce and react to a light?"]
    Light["<b>Light</b><br/>Where is the light and how strong?"]

    Controls -->|"held keys and key presses, read from the window"| Cameraman
    Cameraman -->|"yawed, pitched, dollied: a new Camera"| Camera
    Controls -->|"depth and resolution steps: a new Viewport"| Viewport
    Viewport -->|"for each pixel, asks for its ray"| Camera
    Camera -->|"a Ray built from u, v and the aspect ratio"| Viewport
    Viewport -->|"asks color of the ray, up to depth bounces"| Scene
    Scene -->|"asks hit, keeps the nearest Hit"| Hittable
    Scene -->|"asks obstructed, to know if a shadow falls"| Hittable
    Hittable -->|"a Hit: point, distance, normal and its Material"| Scene
    Polygon["Polygon"] -->|"asks first, skips every triangle on a miss"| Aabb
    ParsedObj -->|"vertices and triangle indices"| Polygon
    Scene -->|"asks scatter, to trace the bounce and its tint"| Material
    Scene -->|"asks respond_to_light, for each light that is not blocked"| Material
    Light -->|"position, color and intensity"| Scene
    Scene -->|"a Vec3 color, or the sky when nothing is hit"| Viewport
```
