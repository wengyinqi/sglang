"""Run shared cache acceptance with the registered native GigaChat config."""
import runpy
from pathlib import Path

import sglang.srt.utils.hf_transformers.common  # noqa: F401

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "mpu_stages" / "correctness.py"), run_name="__main__")
