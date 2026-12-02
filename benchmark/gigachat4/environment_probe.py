"""Read-only inventory of the image dependencies needed by GigaChat 4."""
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys

report = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable,
          "cuda_home": os.environ.get("CUDA_HOME"), "modules": {}, "packages": {}}
for name in ["torch", "transformers", "triton", "flashinfer", "tilelang", "deep_gemm", "sgl_kernel", "cutlass", "xgrammar", "tvm_ffi"]:
    try:
        spec = importlib.util.find_spec(name)
        report["modules"][name] = {"origin": spec.origin if spec else None}
        if spec:
            module = importlib.import_module(name)
            report["modules"][name]["import"] = "passed"
            report["modules"][name]["version"] = getattr(module, "__version__", None)
    except Exception as exc:
        report["modules"][name] = {"import": "failed", "error": repr(exc)}
for dist in importlib.metadata.distributions():
    name = dist.metadata.get("Name", "")
    if any(part in name.lower() for part in ("torch", "transformers", "triton", "tilelang", "gemm", "flash", "sgl", "cutlass", "cuda", "xgrammar", "tvm")):
        report["packages"][name] = dist.version
report["symbol_surfaces"] = {}
for name, symbols in {
    "deep_gemm": ["fp8_mqa_logits", "fp8_paged_mqa_logits", "get_paged_mqa_logits_metadata", "fp8_gemm_nt"],
    "sgl_kernel.flash_mla": ["flash_mla_sparse_fwd", "flash_mla_with_kvcache", "get_mla_metadata"],
    "sgl_kernel.flash_attn": ["flash_attn_varlen_func", "flash_attn_with_kvcache"],
}.items():
    try:
        module = importlib.import_module(name)
        report["symbol_surfaces"][name] = {s: hasattr(module, s) for s in symbols}
    except Exception as exc:
        report["symbol_surfaces"][name] = {"error": repr(exc)}
report["status"] = "passed" if (
    all(x.get("import") == "passed" for x in report["modules"].values())
    and all(all(value is True for value in x.values()) for x in report["symbol_surfaces"].values())
) else "failed"
print(json.dumps(report, indent=2))
if report["status"] != "passed":
    raise SystemExit(1)
