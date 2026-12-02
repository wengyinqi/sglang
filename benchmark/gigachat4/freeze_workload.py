"""Register the native GigaChat config, then freeze shared real-document inputs."""
import runpy
from pathlib import Path

import sglang.srt.utils.hf_transformers.common  # noqa: F401

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "mpu_stages" / "workload.py"), run_name="__main__")
