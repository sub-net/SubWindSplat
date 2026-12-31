use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_windsplat_wgpu::{
    ATLAS_DEPTH_KEYS_WGSL, ATLAS_DEQUANT_WGSL, ATLAS_GPU_ENCODE_WGSL, ATLAS_RADIX_SORT_WGSL,
    ATLAS_UNPACK_WGSL, ATLAS_UNPREDICT_WGSL, SHADER_MODULES,
};

#[test]
fn all_wgsl_modules_parse_and_validate_with_baseline_capabilities() {
    assert!(!SHADER_MODULES.is_empty());
    for (expected_name, expected_src) in [
        ("atlas_unpredict.wgsl", ATLAS_UNPREDICT_WGSL),
        ("atlas_unpack.wgsl", ATLAS_UNPACK_WGSL),
        ("atlas_dequant.wgsl", ATLAS_DEQUANT_WGSL),
        ("atlas_depth_keys.wgsl", ATLAS_DEPTH_KEYS_WGSL),
        ("atlas_radix_sort.wgsl", ATLAS_RADIX_SORT_WGSL),
        ("atlas_gpu_encode.wgsl", ATLAS_GPU_ENCODE_WGSL),
    ] {
        assert!(
            SHADER_MODULES
                .iter()
                .any(|&(name, src)| name == expected_name && src == expected_src),
            "SHADER_MODULES must include {expected_name}"
        );
    }
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
            panic!("WGSL parse failed for {name}:\n{}", err.emit_to_string(src))
        });
        let info = validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "WGSL validation failed for {name}:\n{}",
                err.emit_to_string(src)
            )
        });
        assert!(
            !module.entry_points.is_empty(),
            "{name} must define at least one compute entry point"
        );
        for (idx, ep) in module.entry_points.iter().enumerate() {
            assert_eq!(
                ep.stage,
                naga::ShaderStage::Compute,
                "{name}::{0} must be a compute shader",
                ep.name
            );
            // Verify entry point info exists in validated module info.
            let _ = info.get_entry_point(idx);
        }
    }
}
