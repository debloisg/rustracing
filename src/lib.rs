//! A learning ray tracer, in two generations:
//! - [`v1`]: trait-object primitives + hand-rolled math (the original).
//! - [`v2`]: triangles-only, glam SIMD math, data-driven materials + textures,
//!   per-mesh BVH.
//!
//! [`controls`] is shared: input intent is device data, independent of either
//! renderer's math.

pub mod controls;
pub mod v1;
pub mod v2;
