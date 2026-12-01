"""Save GPU-authored native commands, an asynchronous hold, and CE completion."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from sglang.srt.mem_cache.sparsity.algorithms.quest_bounds_batch_tier import QuestBoundsBatchTier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tier = QuestBoundsBatchTier((4, 4, 64, 2, 32, 2), "cuda", prefetch_mode="lookahead",
                               protect=True, segment_bytes=4096, command_producer="gpu_commands")
    try:
        values = torch.arange(tier.backing_bounds.numel(), dtype=torch.int64) % 101
        tier.backing_bounds.copy_(values.reshape(tier.backing_bounds.shape))
        tier.stage_bounds.fill_(-123)
        requests = torch.tensor([3, 0, 2], dtype=torch.int64, device="cuda")
        pages = torch.tensor([37, 0, 53, 64], dtype=torch.int32, device="cuda")
        observed = torch.empty_like(tier.stage_bounds, device="cpu", pin_memory=True)
        torch.cuda.synchronize()
        tier.set_protected(True, operation="attention")
        torch.cuda.current_stream().synchronize()
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages)
        torch.cuda.current_stream().synchronize()
        deadline = time.monotonic() + 5
        while True:
            held = tier.statistics(synchronize=False)
            if held["counters"]["submitted_batches"] == 1:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("native publication did not complete")
            time.sleep(0.001)
        before = tier.engine.command_snapshot(0)
        observed.copy_(tier.stage_bounds, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        assert observed[0].eq(-123).all().item()
        assert before["state"] == 2 and before["completed"] == 0
        assert held["counters"]["cpu_publication_batches"] == held["counters"]["doorbell_writes"] == 1
        assert held["counters"]["completed_batches"] == held["counters"]["host_batch_api_calls"] == 0
        tier.set_protected(False, operation="attention")
        tier.engine.wait_layer(0)
        done = tier.statistics()
        after = tier.engine.command_snapshot(0)
        assert before["words"] == after["words"] and after["completed"] == 1
        for request in requests.tolist():
            count = pages[request].item()
            torch.testing.assert_close(tier.stage_bounds[0, request, :count].cpu(),
                                       tier.backing_bounds[0, request, :count], atol=0, rtol=0)
            assert tier.stage_bounds[0, request, count:].eq(-123).all().item()
        assert tier.stage_bounds[0, 1].eq(-123).all().item()
        counters = done["counters"]
        assert counters["cpu_publication_batches"] == counters["doorbell_writes"] == counters["completed_batches"] == 1
        assert counters["gpu_generated_command_dwords"] == done["publication_provider"]["published_dwords"] == before["dwords"]
        receipt = {"passed": True, "command_producer": "gpu_native_hopper_method_stream",
                   "published_before_payload_completion": True, "payload_equal": True,
                   "snapshot_held": before, "snapshot_completed": after,
                   "statistics_held": held, "statistics_completed": done}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"passed": True, "copies": before["copies"],
                          "checkpoints": before["checkpoints"], "dwords": before["dwords"],
                          "bytes": before["bytes"], "publications": 1, "doorbells": 1,
                          "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))
    finally:
        tier.close()


if __name__ == "__main__":
    main()
