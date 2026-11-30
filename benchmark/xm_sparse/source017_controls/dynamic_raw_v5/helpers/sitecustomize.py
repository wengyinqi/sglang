"""Opt-in external NON-TIMED source017 recorder; never enabled implicitly."""
import os
if os.environ.get("XM_TRAJECTORY214_CONFIG"):
    try:
        from record214 import install_import_hook
        install_import_hook(os.environ["XM_TRAJECTORY214_CONFIG"])
    except BaseException:
        import sys
        sys.stderr.write("Source017 trajectory214 startup rejected; diagnostic hook was not installed.\n")
        sys.stderr.flush()
        os._exit(78)
