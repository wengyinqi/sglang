"""Explicit opt-in import hook for independent source017 instrumentation."""
import os

if os.environ.get("SGLANG_XM_GRAPH_OBSERVER_ENABLED") == "1":
    try:
        from xm_graph_observer031 import install_import_hook
        install_import_hook(os.environ["SGLANG_XM_GRAPH_OBSERVER_IDENTITY"])
    except BaseException:
        # Python normally suppresses sitecustomize errors. Fail closed instead.
        import traceback
        traceback.print_exc()
        os._exit(78)
