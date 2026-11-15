"""Registers EPD-YOLO's custom modules with Ultralytics so they can be
referenced by name (``C3k2_DCN_MPCA``, ``MEPE``) from a model YAML.

Call :func:`register_epd_modules` once, before constructing a
``ultralytics.YOLO(...)`` model from one of the architecture YAMLs in
``configs/model/``. It is safe to call multiple times.
"""
import inspect

from .blocks import Bottleneck_DCN_MPCA, C3k2_DCN_MPCA, Conv
from .dcnv2 import DCNv2
from .mepe import MEPE
from .mpca import MPCA

_NOVEL_MODULES = (DCNv2, MPCA, Bottleneck_DCN_MPCA, C3k2_DCN_MPCA, MEPE)

_registered = False


def register_epd_modules():
    """Make DCNv2 / MPCA / C3k2_DCN_MPCA / MEPE resolvable inside Ultralytics.

    This patches, in memory only (nothing is written to the installed
    ``ultralytics`` package on disk):

    1. ``ultralytics.nn.modules`` / ``ultralytics.nn.tasks`` — attaches the
       classes as module attributes so ``getattr(tasks_pkg, "MEPE")`` etc.
       resolve.
    2. ``tasks_pkg.base_modules`` (if present on the installed Ultralytics
       version) — adds the novel modules to the "base" set so they're
       treated correctly when ``parse_model`` resolves ``args``.
    3. ``tasks_pkg.parse_model`` — re-execs its source with
       ``C3k2_DCN_MPCA`` and ``MEPE`` inserted next to ``C3k2`` /
       ``RepNCSPELAN4`` / ``C2fAttn`` in the lists of modules that accept
       channel-count args, so the architecture YAML parses correctly.
    """
    global _registered
    if _registered:
        return

    import ultralytics.nn.modules as modules_pkg
    import ultralytics.nn.tasks as tasks_pkg

    for mod in _NOVEL_MODULES:
        setattr(modules_pkg, mod.__name__, mod)
        setattr(tasks_pkg, mod.__name__, mod)
    # Also expose the shared Conv helper in case a YAML references it directly.
    setattr(modules_pkg, "Conv", getattr(modules_pkg, "Conv", Conv))

    if hasattr(tasks_pkg, "base_modules"):
        base_set = set(tasks_pkg.base_modules)
        base_set.update(_NOVEL_MODULES)
        tasks_pkg.base_modules = frozenset(base_set)

    try:
        src = inspect.getsource(tasks_pkg.parse_model)
        src_patched = src.replace(
            "            C3k2,\n            RepNCSPELAN4,",
            "            C3k2,\n            C3k2_DCN_MPCA,\n            MEPE,\n            RepNCSPELAN4,",
        )
        src_patched = src_patched.replace(
            "            C3k2,\n            C2fAttn,",
            "            C3k2,\n            C3k2_DCN_MPCA,\n            C2fAttn,",
        )
        env = tasks_pkg.__dict__
        exec(src_patched, env)  # noqa: S102 - patching a known, trusted function source
        tasks_pkg.parse_model = env["parse_model"]
    except Exception as exc:  # pragma: no cover - depends on installed ultralytics version
        print(f"[epd_yolo] Notice: parse_model patch skipped ({exc}). "
              "If model construction fails with an unknown-module error, "
              "your installed ultralytics version's parse_model source has "
              "changed and the patch strings above need updating.")

    _registered = True
    print("[epd_yolo] Registered DCNv2, MPCA, C3k2_DCN_MPCA, MEPE with Ultralytics.")
