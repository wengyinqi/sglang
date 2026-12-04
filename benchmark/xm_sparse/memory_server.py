"""Launch the normal server with independent memory hooks in spawn workers."""

import json
import os
import sys
from pathlib import Path

from memory_hooks import install_hooks

# Top-level execution is deliberate: multiprocessing spawn imports __mp_main__.
# The config path and wrapper __main__ are inherited by each scheduler worker.
config_path = os.environ.get("SGLANG_PHASE1_MEMORY_CONFIG")
if config_path:
    install_hooks(json.loads(Path(config_path).read_text(encoding="utf-8")))


def main():
    if not config_path:
        raise ValueError(
            "Independent memory wrapper requires SGLANG_PHASE1_MEMORY_CONFIG"
        )
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
