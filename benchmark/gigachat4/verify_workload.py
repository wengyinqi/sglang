"""Verify frozen document inputs and the GigaChat tokenizer used to encode them."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gigachat_workload", HERE.parent / "mpu_stages" / "workload.py")
WORKLOAD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WORKLOAD)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    manifest = WORKLOAD.load_manifest(args.manifest, lengths=[8192, 32768], count=8)
    for name, expected in manifest["tokenizer_files"].items():
        actual = hashlib.sha256((args.model / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen inputs use a different tokenizer: {name}")
    print("GIGACHAT_FROZEN_WORKLOAD_VERIFIED", flush=True)
