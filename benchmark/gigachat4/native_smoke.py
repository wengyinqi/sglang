"""Load the pinned target-only model and save raw native-HBM responses."""
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gigachat_stage_run", HERE.parent / "mpu_stages" / "run.py")
RUN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUN)


def health_input_ids(tokenizer):
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Compute 17 + 25. Answer with the number only."}],
        tokenize=True, add_generation_prompt=True, reasoning=False, return_dict=False,
    )
    # Transformers 5 defaults to BatchEncoding; the native API expects IDs.
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    inputs = list(encoded)
    if not inputs or any(type(token) is not int or token < 0 for token in inputs):
        raise ValueError("Health-check tokenizer must return one nonempty token-ID sequence")
    return inputs


def main():
    stage, args = RUN.STAGE.parse_args(sys.argv[1:])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = RUN.STAGE.server_command(stage, args, "hbm", max(args.input_lens), None)
    record = {"status": "planned", "model": stage["default_model"],
              "revision": stage["default_revision"], "storage": "native_hbm",
              "command": command}
    destination = args.output_dir / "native-smoke.json"
    RUN.COMMON.write_manifest(destination, record)
    if not args.execute:
        return
    # Register SGLang's pinned native config before tokenizer auto-resolution.
    import sglang.srt.utils.hf_transformers.common  # noqa: F401
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    inputs = health_input_ids(tokenizer)
    process = None
    try:
        with (args.output_dir / "native-smoke-server.log").open("w", encoding="utf-8") as log:
            process = RUN.COMMON.start_server(args, command, log, trace_dir=args.output_dir / "trace")
            RUN.COMMON.wait_ready(process, args.port, args.startup_timeout)
            record["server_info"] = RUN.COMMON.request_json(args.port, "get_server_info")
            record["input_ids"] = inputs
            record["response"] = RUN.COMMON.request_json(
                args.port, "generate", {
                    "input_ids": inputs, "sampling_params": {
                        "temperature": 0, "max_new_tokens": args.output_len,
                        "ignore_eos": False},
                    "return_logprob": True, "stream": False},
                timeout=args.benchmark_timeout,
            )
            if not record["response"].get("meta_info", {}).get("completion_tokens", 0):
                raise RuntimeError("Native model emitted no tokens")
            record["actual_prompt_tokens"] = len(inputs)
            numbers = re.findall(r"(?<!\d)-?\d+(?!\d)", record["response"].get("text", ""))
            record["arithmetic_answer_correct"] = bool(numbers and numbers[-1] == "42")
            if not record["arithmetic_answer_correct"]:
                raise RuntimeError("Native target failed the 17 + 25 health check; inspect saved raw response")
            record["status"] = "success"
    except Exception as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        if process is not None:
            RUN.COMMON.stop_server(process)
        RUN.COMMON.write_manifest(destination, record)
    print("NATIVE_HBM_MODEL_SMOKE_PASSED", flush=True)


if __name__ == "__main__":
    main()
