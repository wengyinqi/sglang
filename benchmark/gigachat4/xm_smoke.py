"""Run a short same-source, real-document XM decode check before formal runs."""

import argparse
from pathlib import Path

import kindex_campaign as campaign
import kindex_review as review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=campaign.XM_ARMS,
        default=("resident", "fused-resident", "fused-lookahead"),
    )
    args = parser.parse_args()
    args.request_capacity = 32
    args.physical_slots = 131072
    args.port = 31011
    args.revision = None
    args.seed = 1729
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for arm in args.arms:
        recipe_path = root / (arm + ".json")
        campaign.RUN.COMMON.write_manifest(recipe_path, campaign.recipe(arm))
        output = root / arm
        case = {
            "id": arm,
            "arm": arm,
            "output": str(output),
            "command": campaign.worker_command(
                args,
                "performance",
                recipe_path,
                output,
                count=1,
                concurrency=1,
                output_len=48,
                cohort=False,
            ),
        }
        campaign.run_case(case, root)
        manifest = campaign.read(output / "manifest.json")
        (group,) = manifest["groups"]
        (sample,) = group["cases"]
        (raw,) = campaign.RUN.ANALYZE.read_jsonl(sample["result_path"])
        campaign.RUN.COMMON.check_result(raw, 1, 16384, 48)
        # Verify actual bulk publication and drained bytes for the offload arm.
        results.append(
            {"case": case, "native": review.native_proof(manifest, arm), "raw": raw}
        )
        campaign.RUN.COMMON.write_manifest(
            root / "smoke.json",
            {
                "status": "passed" if len(results) == len(args.arms) else "running",
                "arms": results,
            },
        )


if __name__ == "__main__":
    main()
