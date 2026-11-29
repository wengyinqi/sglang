"""Fail-closed combined bootstrap; captured-QKV module bytes are unchanged."""
import os
import sys
import traceback

try:
    if os.environ.get("SGLANG_XM_LOCAL_QKV_CONFIG"):
        import hashlib
        import json
        from pathlib import Path
        capture_config=json.loads(Path(os.environ["SGLANG_XM_LOCAL_QKV_CONFIG"]).read_text(encoding="utf-8"))
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=capture_config["capture_bootstrap_sha256"]:
            raise RuntimeError("Combined QKV bootstrap bytes changed")
        identity_path=Path(os.environ["SGLANG_XM_GRAPH_OBSERVER_IDENTITY"])
        graph_identity=json.loads(identity_path.read_text(encoding="utf-8"))
        bootstrap=identity_path.parent/"sitecustomize.py"
        if hashlib.sha256(bootstrap.read_bytes()).hexdigest()!=graph_identity["sitecustomize_sha256"]:
            raise RuntimeError("Frozen Graph bootstrap bytes changed")
        exec(compile(bootstrap.read_bytes(),str(bootstrap),"exec"),{"__file__":str(bootstrap),"__name__":"frozen_graph_sitecustomize031"})
        import xm_local_qkv034
        xm_local_qkv034.install_import_hook(os.environ["SGLANG_XM_LOCAL_QKV_CONFIG"])
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(78)
