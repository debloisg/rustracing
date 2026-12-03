# rustracing

A ray tracer in Rust, built to learn the language, with pragmatic objects as the design approach. The CPU version (`rustracing`, `rustracing_rayon`) was written 100% without AI. The v2 and GPU versions (`rustracing_v2`, `rustracing_v2_gpu`, wgpu) were not.

```
cargo run --release --bin rustracing_v2_gpu
```

The default scene loads `assets/Chicken_01.obj`, which is not included in this repository. Put any OBJ model at that path, or the programs and the OBJ parser test will fail to find it.

## The objects of the CPU version

Each object does one job and gets everything it needs as arguments. Nothing is mutated: moving the camera or changing a setting returns a new `Camera` or `Viewport`. An arrow means "uses". Arrows only go down, the leaves use nobody, and only `run()` knows all the objects.

```mermaid
flowchart TD
    run["run()<br/>wires everything"]
    Viewport["Viewport<br/>immutable value"]
    Cameraman["Cameraman<br/>immutable value"]
    Camera["Camera<br/>immutable value"]
    Controls["Controls<br/>plain data"]
    Scene["Scene<br/>list of Hittable and Light"]
    Hittable{{"Hittable<br/>trait"}}
    Material{{"Material<br/>trait"}}
    Shapes["Sphere, Plane, Triangle, Polygon"]
    Materials["Metal, Matte, Glossy"]
    Light["Light<br/>plain data"]
    ParsedObj["ParsedObj<br/>plain data"]
    Aabb["Aabb<br/>plain data"]

    run --> Viewport
    run --> Cameraman
    run --> Scene
    Viewport --> Scene
    Viewport --> Camera
    Viewport --> Controls
    Cameraman --> Camera
    Cameraman --> Controls
    Scene --> Hittable
    Scene --> Light
    Shapes -.->|implement| Hittable
    Shapes --> Material
    Shapes --> ParsedObj
    Shapes --> Aabb
    Materials -.->|implement| Material
```

`Vec3`, `Ray` and `Mat4` are small plain values used by all the objects, so they are left out of the diagram.

| Object | Kind | The question it answers | How it answers |
|---|---|---|---|
| `Controls` | plain data | What does the player want this frame? | Reads the held keys once, then is just numbers. |
| `Cameraman` | immutable value (two rates) | How should the camera move? | Takes a `Camera`, the `Controls` and the elapsed time, returns a new `Camera`. |
| `Camera` | immutable value | Which way does the ray of this pixel go? | Builds a `Ray` from the pixel position and the aspect ratio. |
| `Viewport` | immutable value | How many pixels, and how many bounces? | Holds the settings, then asks the `Camera` for each pixel's ray and the `Scene` for its colour. |
| `Scene` | object | What colour does this ray see? | Finds the nearest hit, checks shadows, adds the `Material` response and recurses for bounces. |
| `Hittable` | trait | Does this ray touch you, and where? | Each shape returns a `Hit` or nothing. |
| `Material` | trait | How do you bounce a ray and react to a light? | Each material returns a bounced ray and tint, and the light it reflects. |
| `Light` | plain data | Where is the light, and how strong? | Is only a position, a colour and an intensity. |
| `ParsedObj` | plain data | Which triangles are in this OBJ file? | Parses the text into vertices and triangle indices. |
| `Aabb` | plain data | Can this ray touch anything in this box? | A cheap box test that lets `Polygon` skip all its triangles on a miss. |

Because the objects take their inputs as arguments, most can be tested with no window and no GPU. Tests exist today for `Vec3`/`Mat4`, `ParsedObj`, `Camera` and `Cameraman`. `Scene` and the shapes have none yet.
