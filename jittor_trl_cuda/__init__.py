"""Optional CUDA extension for TRL, installed with jittor-trl."""


def enable():
    """Enable first-order kernels in the current Jittor torch process."""
    from jittor.compat.module_patcher import install_module_patches, register_module_patch
    from jittor_trl import arm
    from ._cuda import TARGETS, patch
    arm()
    for path in TARGETS:
        register_module_patch(path, patch)
    report = install_module_patches(load_entry_points=False)
    if not report.ok:
        raise RuntimeError("Could not enable the TRL CUDA adapter")
    return report
