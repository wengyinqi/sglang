"""Independent v1 contract for R15..17; frozen060/042 remain exact R14."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

R_VALUES = (14, 15, 16, 17)
ARMS = ("baseline", "fused", "combined")
ORDERS = (
    ("baseline", "fused", "combined"),
    ("fused", "combined", "baseline"),
    ("combined", "baseline", "fused"),
)
BUDGET = 8 << 30
MARKER = {
    "source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10",
    "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84",
    "provenance": "git_archive",
}
CORE = {
    "files": 1973,
    "sha256": "d763476a8bc735c8197a9c0208a49493e0c4a66eb9c34974b46ccd5615fcade0",
}
BENCHMARK = {
    "files": 174,
    "sha256": "3564e58dcd85ffbf8d787f7531442a42559cea5ff87a3c9f1d29d1c6295508d2",
}
INPUT_SHA = "868559735e958776c93e9d9627148581c39084a694748f2015753d8e031091b5"
PINS = {
    "source017_named8g_pressure060.py": "cf5268fed34aac1613876c836c456cfc9f1fb201db893b50d8d8958bf02f81d3",
    "source017_capacity_raw_review042.py": "abe949fd1209b9e2791eb95eaa1d87fec6b9a155867f0891f2c6355cedf30bae",
    "source017_capacity_report_append043.py": "00c6a6162601c0d4b8eb54c9bfb5e7ff34174791955b8bd429056fcfc4d96c81",
}
PREREQUISITE_PINS = {
    "original_control_independent_review": "cb525a0b80fa139fbba5cdcf7c5bf953e497643e9772dc8c61183a5caa0952d7",
    "original_QKV_GPU_replay_independent_review": "fa6c685af60510d546b7446b3d1214d265b4af7ddd69e78bcb43eca8688a0b71",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, "Invalid integer " + label)
    return value


def validate_R(R):
    require(
        type(R) is int and R in R_VALUES,
        "New physical-cap frontier v1 requires exact R14/R15/R16/R17; frozen060 R14 and R18 remain separate protocols",
    )
    return R


def identity(path):
    path = Path(path)
    data = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def owner_shapes(R, arm):
    validate_R(R)
    require(arm in ARMS, "Unknown frontier arm")
    return {
        "running_Quest_minmax": [48, R, 4, 128],
        "resident_page_bounds": [48, R, 265, 4, 128, 2] if arm != "combined" else None,
        "offloaded_page_bounds": [48, R, 265, 4, 128, 2] if arm == "combined" else None,
        "double_buffered_page_bounds": (
            [2, R, 265, 4, 128, 2] if arm == "combined" else None
        ),
        "compute_K_or_V_owner": "[physical_KV_slots+64,4,128] BF16,48 layers each",
        "KV_bytes_per_logical_token": 98304,
        "metadata_context_tokens": 16902,
        "summary_pages": 265,
    }


def RAM_contract(R):
    validate_R(R)
    planned = 77315702784 + R * 266 * 98304
    return {
        "minimum_required_bytes": planned + (12 << 30),
        "effective_allowed_nodes": [0],
        "planned_backing_and_summary_bytes": planned,
        "host_reserve_bytes": 12 << 30,
        "request_slots_R": R,
        "scope": "New-R original98304/r8 backing andP266 host-summary bound plus12GiB reserve; same minimum before launch and after unchanged native stop. Never reuse the R14 minimum.",
    }


def pressure_budget(calibrated_backend):
    integer(calibrated_backend, "same-R calibrated backend")
    require(
        calibrated_backend < BUDGET,
        "Calibrated backend exhausts8GiB; preserve failure and stop",
    )
    return BUDGET - calibrated_backend


def validate_authorization(auth, plan_path, runner_path, R, phase):
    validate_R(R)
    require(
        phase in ("calibration", "allocation_calibration", "pressure"),
        "Unknown frontier phase",
    )
    require(
        auth.get("authorized_by") == "/root"
        and auth.get("gpu_execution_allowed") is True
        and auth.get("R") == R
        and type(auth.get("R")) is int
        and auth.get("phase") == phase
        and auth.get("only_this_R_and_phase") is True
        and auth.get("larger_R_or_other_phase_authorized") is False,
        "Fresh exact-R exact-phase root authorization required",
    )
    require(
        auth.get("plan") == identity(plan_path)
        and auth.get("runner") == identity(runner_path),
        "Root authorization does not bind exact plan/runner bytes and path",
    )
    require(
        auth.get("RAM_contract") == RAM_contract(R),
        "Root authorization changes original new-R RAM gate",
    )
    return auth


def validate_prerequisite(value, *, resolver=None):
    require(
        value.get("kind") == "source017_R14_mechanism_prerequisite_v1"
        and value.get("source_marker") == MARKER
        and value.get("source_core") == CORE,
        "Original R14 source-pinned mechanism prerequisite missing",
    )
    require(
        value.get("original_control_R") == 14
        and value.get("all6_modes_and12_full512_comparisons") is True
        and value.get("all3_R14_lifecycle_cases") is True
        and value.get("eight_QKV_R14_metadata_and_actual_GPU_replay") is True,
        "Original R14 control/lifecycle/QKV metadata and GPU arithmetic must be complete",
    )
    require(
        value.get("proves_new_R_lifecycle") is False
        and value.get("proves_new_R_tensor_equivalence") is False,
        "R14 prerequisite cannot be relabeled as new-R lifecycle/tensor evidence",
    )
    for name in (
        "original_control_independent_review",
        "original_QKV_GPU_replay_independent_review",
    ):
        item = value.get(name)
        actual_path = item["path"] if resolver is None else resolver(item)
        require(
            isinstance(item, dict)
            and all(
                identity(actual_path)[key] == item[key] for key in ("bytes", "sha256")
            )
            and (resolver is not None or identity(actual_path)["path"] == item["path"]),
            "Prerequisite raw review bytes changed: " + name,
        )
        require(
            item["sha256"] == PREREQUISITE_PINS[name],
            "Only exact independently accepted original067/078 reviews are mechanism prerequisites",
        )
    control_ref = value["original_control_independent_review"]
    control = read(control_ref["path"] if resolver is None else resolver(control_ref))
    require(
        control.get("kind")
        == "complete_source017_R14_QKV037_original043_independent_raw_review059"
        and control.get("status") == "passed_complete_independent_control_raw_review"
        and control.get("source_marker") == MARKER
        and control.get("source_core") == CORE
        and control.get("complete_restored_benchmark174") == BENCHMARK
        and control.get("all18_original_rounds") is True,
        "Original control review has wrong source/status/full-round scope",
    )
    modes = control.get("all_six_modes", [])
    require(
        len(modes) == 6
        and {(row.get("arm"), row.get("eager")) for row in modes}
        == {(arm, eager) for arm in ARMS for eager in (True, False)},
        "Original control review lacks all six actual modes",
    )
    for row in modes:
        require(
            row.get("lifecycle_cases")
            == ["abort_decode", "abort_prefill", "retract_decode"]
            and len(row.get("rounds", [])) == 3
            and all(item.get("RID_count") == 14 for item in row["rounds"]),
            "Original R14 lifecycle/round scope incomplete",
        )
    comparisons = control.get("independent12_comparisons", [])
    require(
        len(comparisons) == 12
        and {
            (row.get("arm"), row.get("eager"), row.get("round")) for row in comparisons
        }
        == {
            (arm, eager, ordinal)
            for arm in ("fused", "combined")
            for eager in (True, False)
            for ordinal in range(3)
        }
        and all(
            row.get("exact_all14x512_greedy") is True
            and type(row.get("maximum_LP_error")) in (int, float)
            and 0 <= row["maximum_LP_error"] <= 0.02
            for row in comparisons
        ),
        "Original R14 full512 direct comparisons incomplete",
    )
    qkv = control.get("QKV", {})
    require(
        qkv.get("capture_gate", {}).get("snapshots") == 8
        and qkv["capture_gate"].get("request_slots_R")
        == qkv["capture_gate"].get("actual_batch_B")
        == 14
        and qkv.get("native_binding", {}).get("status")
        == "passed_complete_native_QKV_sequence_RID_ordinal_binding"
        and len(qkv.get("snapshot_bytes", [])) == 8,
        "Original eight R14 QKV metadata bindings incomplete",
    )
    gpu_ref = value["original_QKV_GPU_replay_independent_review"]
    gpu = read(gpu_ref["path"] if resolver is None else resolver(gpu_ref))
    require(
        gpu.get("kind") == "source017_localQKV035_independent_raw072"
        and gpu.get("status")
        == "passed_eight_strict_original_raw_attention_observations"
        and gpu.get("complete_control043_review067", {}).get("sha256")
        == PREREQUISITE_PINS["original_control_independent_review"]
        and gpu.get(
            "source1973_benchmark174_and_capture_native_probe_tools_before_after_exact"
        )
        is True
        and gpu.get("stdout_records_exactly_match_original035") is True
        and gpu.get("model_LP_tolerance_reused") is False,
        "Actual035 strict GPU replay is not tied to the complete original control",
    )
    snapshots = gpu.get("all_eight_snapshots", [])
    require(
        len(snapshots) == 8
        and {(row.get("decode_ordinal"), row.get("layer")) for row in snapshots}
        == {(ordinal, layer) for ordinal in (1, 65) for layer in (0, 23, 38, 47)},
        "Actual035 GPU replay coverage incomplete",
    )
    for row in snapshots:
        record = row.get("strict_original_record", {})
        for key in (
            "same_dense_fi_vs_saved_fi",
            "mma_vs_fi",
            "mapped_vs_hot",
            "graph_hot_vs_fi",
            "graph_mapped_vs_fi",
        ):
            observation = record.get(key, {})
            require(
                observation.get("torch_equal") is True
                and type(observation.get("unequal")) is int
                and observation["unequal"] == 0
                and type(observation.get("max_abs")) in (int, float)
                and observation["max_abs"] == 0
                and type(observation.get("rms")) in (int, float)
                and observation["rms"] == 0,
                "Actual035 GPU arithmetic is not strict bitwise exact",
            )
        require(
            all(
                record.get(key) is True
                for key in (
                    "mapped_refill_k_exact",
                    "mapped_refill_v_exact",
                    "graph_refill_k_exact",
                    "graph_refill_v_exact",
                    "graph_addresses_stable",
                )
            ),
            "Actual035 refill/Graph identity incomplete",
        )
    require(
        all(
            control.get(key) is False
            for key in (
                "full_large_HBM_model_proof",
                "capacity_result",
                "performance_result",
                "MPU_P2P_proof",
                "original_files_rewritten",
            )
        )
        and all(
            gpu.get(key) is False
            for key in ("full_model_HBM_proof", "performance_result", "MPU_P2P_proof")
        ),
        "Original mechanism prerequisite cannot become capacity/full-HBM/MPU/performance proof",
    )
    return value


def load_support(pressure_tools, review_tools, R):
    validate_R(R)
    for filename, directory in (
        ("source017_named8g_pressure060.py", pressure_tools),
        ("source017_capacity_raw_review042.py", review_tools),
        ("source017_capacity_report_append043.py", review_tools),
    ):
        require(
            identity(Path(directory) / filename)["sha256"] == PINS[filename],
            "Frozen R14 generic support changed: " + filename,
        )
    sys.path.insert(0, str(review_tools))
    raw = load(
        Path(review_tools) / "source017_capacity_raw_review042.py",
        "frontier_v1_frozen_raw042",
    )
    legacy = load(
        Path(pressure_tools) / "source017_named8g_pressure060.py",
        "frontier_v1_frozen_generic060",
    )
    # Explicit v1 adapter parameterizes only generic trace/start-cleanup helpers.
    # The original files, their standalone R14 API and CPU receipts stay intact.
    legacy.R = R
    return legacy, raw
