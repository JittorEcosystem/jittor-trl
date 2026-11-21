"""TRL integration identity and optional source-pinned adapter registration."""
__version__ = "2.0.0.dev1"


def register(register_module_patch):
    from ._gfpo import _TARGET, patch
    register_module_patch(_TARGET, patch)


def arm():
    """Explicitly load this adapter after a Jittor-first composition."""
    from jittor.compat.module_patcher import install_module_patches
    report = install_module_patches(expected_entry_points=("jittor_trl",))
    if not report.ok or not any(item.name == "jittor_trl" and item.status in ("loaded", "already_loaded") for item in report.results):
        raise RuntimeError("jittor-trl adapter entry point could not be activated")
    return report


__all__ = ["arm", "register"]
