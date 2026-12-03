//! Naga-validate the ray tracer shader on the host, so a WGSL regression fails
//! `cargo test` without needing a GPU (this repo verifies renders headlessly).

#[test]
fn raytrace_wgsl_is_valid() {
    let src = include_str!("../src/v2/gpu/raytrace.wgsl");
    let module = naga::front::wgsl::parse_str(src).expect("wgsl should parse");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).expect("wgsl should validate");
}
