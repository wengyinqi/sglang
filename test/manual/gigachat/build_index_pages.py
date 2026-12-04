"""Build the independent publisher against pinned NVIDIA headers, then preload it.

Only userspace code is built. The NVIDIA source directory supplies headers and
is never built or installed. Pass a command after --exec to launch the probe or
SGLang with the provider loaded before CUDA context initialization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvidia-source", type=Path, required=True)
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compiler", default="g++-13")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--exec", dest="command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("the Hopper native publisher is built and run on Linux")
    nvidia = args.nvidia_source.resolve(strict=True)
    if "595.99.02" not in (nvidia / "version.mk").read_text():
        parser.error("NVIDIA headers must be the pinned 595.99.02 release")
    source = args.source or (
        Path(__file__).resolve().parents[3]
        / "python/sglang/kernels/jit/csrc/xm_hopper_queue.cpp"
    )
    source = source.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    library = output / "libxm_hopper_queue.so"
    include_roots = [
        nvidia / "src/common/sdk/nvidia/inc",
        nvidia / "src/common/sdk/nvidia/inc/class",
        nvidia / "src/common/sdk/nvidia/inc/alloc",
        nvidia / "src/nvidia/arch/nvalloc/unix/include",
        nvidia / "src/common/inc",
        nvidia / "src/nvidia/inc",
        nvidia / "kernel-open/nvidia-uvm",
        nvidia / "kernel-open/common/inc",
        args.cuda_root / "include",
    ]
    command = [
        args.compiler,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-fPIC",
        "-shared",
        "-pthread",
        str(source),
        "-o",
        str(library),
        *("-I" + str(path) for path in include_roots),
        "-L" + str(args.cuda_root / "lib/stubs"),
        "-lcuda",
    ]
    result = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (output / "build.log").write_text(result.stdout)
    metadata = {
        "driver_version": "595.99.02",
        "driver_source_revision": "e394a404108a9ce5bba988c1dddf694dabbd4a43",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "lifecycle_header_sha256": hashlib.sha256(
            source.with_name("xm_hopper_queue_lifecycle.h").read_bytes()
        ).hexdigest(),
        "command": command,
        "returncode": result.returncode,
        "library": str(library),
    }
    if result.returncode == 0:
        metadata["library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    (output / "build.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    print(json.dumps(metadata))
    if args.command:
        environment = os.environ.copy()
        environment["LD_PRELOAD"] = str(library) + (
            ":" + environment["LD_PRELOAD"] if environment.get("LD_PRELOAD") else ""
        )
        return subprocess.run(args.command, env=environment, check=False).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
