"""Fresh R4 non-timed /generate client with RID bound BEFORE HTTP; no benchmark claims."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
from shadow214 import canonical, digest, require
from record214 import validate_config


def run_request(row, endpoint, output):
    body = {"rid": row["rid"], "input_ids": row["prompt_ids"], "stream": False, "return_logprob": True, "logprob_start_len": -1, "top_logprobs_num": 0, "sampling_params": {"temperature": 0, "top_k": 1, "max_new_tokens": 512, "ignore_eos": True, "sampling_seed": 1729}}
    (output / ("request-row" + str(row["input_row"]) + ".json")).write_bytes(canonical(body))
    request = urllib.request.Request(endpoint, data=canonical(body), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7200) as response:
        raw = response.read()
    path = output / ("response-row" + str(row["input_row"]) + ".json")
    with path.open("xb") as stream: stream.write(raw)
    result = json.loads(raw)
    meta = result["meta_info"]
    require(meta["id"] == row["rid"], "HTTP actual RID differs from before-HTTP binding")
    tokens = meta["output_token_logprobs"]
    require(len(tokens) == 512 and all(len(t) >= 2 and type(t[1]) is int for t in tokens), "Missing actual HTTP full512 greedy/LP")
    return {"rid": row["rid"], "input_row": row["input_row"], "raw_sha256": hashlib.sha256(raw).hexdigest(), "greedy_ids": [t[1] for t in tokens], "sampled_logprobs": [t[0] for t in tokens], "performance_result": False, "capacity_result": False}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True); p.add_argument("--endpoint", required=True); p.add_argument("--output-dir", type=Path, required=True); args = p.parse_args()
    config = validate_config(json.loads(args.config.read_text()))
    require(len(config["request_rows"]) == 4, "First diagnostic client is R4 only")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(run_request, row, args.endpoint, args.output_dir) for row in config["request_rows"]]
        results = [future.result() for future in futures]
    (args.output_dir / "HTTP-full512214.json").write_text(json.dumps({"kind": "fresh_non_timed_HTTP_R4_full512214", "request_rows": results, "client_concurrency": 4, "performance_result": False, "capacity_result": False}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
