"""Build actual controlled140 requests from explicit restored origin custody.

This CPU tool never rewrites raw evidence or starts GPU/model work. It accepts
only the new190 controlled namespace. A built request is pending strict replay,
not a passed result. Original184 D paths remain explicit identity aliases.
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import re

import source017_native_metadata_pressure_review140 as REVIEW


def require(value, message):
    REVIEW.require(value, message)


def origin_path(value):
    require(isinstance(value, str) and (value.startswith("/") or re.match(r"^[dD]:[\\/]", value)), "Exact absolute D/Linux origin required")
    return value


class Catalog:
    def __init__(self, value):
        require(value.get("kind") == "source017_restored_origin_catalog_v1" and value.get("synthetic_CPU_fixture") is not True, "Actual explicit restored-origin catalog required")
        rows = value.get("artifacts")
        require(isinstance(rows, list) and rows, "Empty origin catalog")
        self.rows, self.origins, canonical = [], {}, {}
        for source in rows:
            require(isinstance(source, dict) and set(source) <= {"path", "bytes", "sha256", "origin_path", "origin_aliases"}, "Unknown origin catalog fields")
            path = REVIEW.evidence_path(source["path"])
            actual = REVIEW.RAW.identity(path)
            require(type(source.get("bytes")) is int and all(actual[key] == source.get(key) for key in ("path", "bytes", "sha256")), "Catalog actual bytes/SHA changed")
            origins = [origin_path(source["origin_path"]), *(origin_path(item) for item in source.get("origin_aliases", [])), actual["path"]]
            key = (actual["bytes"], actual["sha256"])
            if key not in canonical:
                row = {**actual, "origin_path": origins[0], "origin_aliases": []}
                canonical[key] = row
                self.rows.append(row)
            row = canonical[key]
            for origin in origins:
                old = self.origins.get(origin)
                require(old is None or old is row, "Ambiguous explicit origin identity: " + origin)
                self.origins[origin] = row
                if origin != row["origin_path"] and origin not in row["origin_aliases"]:
                    row["origin_aliases"].append(origin)

    def row(self, reference):
        origin = reference.get("path") if isinstance(reference, dict) else reference
        require(isinstance(origin, str) and origin in self.origins, "Missing explicit catalog origin: " + str(origin))
        row = self.origins[origin]
        if isinstance(reference, dict):
            require(type(reference.get("bytes")) is int and all(reference.get(key) == row[key] for key in ("bytes", "sha256")), "Embedded original identity differs: " + origin)
        return row

    def json(self, reference):
        value = REVIEW.RAW.decode_json(Path(self.row(reference)["path"]).read_text(encoding="utf-8"))
        require(isinstance(value, dict) and value.get("synthetic_CPU_fixture") is not True, "Synthetic or nonobject catalog JSON cannot become actual evidence")
        return value


class Builder:
    def __init__(self, catalog):
        self.catalog, self.bindings, self.names = catalog, [], {}

    def bind(self, name, reference, role="native_manifest"):
        require(name not in self.names, "Duplicate logical binding: " + name)
        row = self.catalog.row(reference)
        origin = reference["path"] if isinstance(reference, dict) else reference
        record = {"name": name, "role": role, **{key: row[key] for key in ("path", "bytes", "sha256")}, "origin_path": origin, "origin_aliases": sorted(set((row["origin_path"], *row["origin_aliases"])) - {origin})}
        self.bindings.append(record)
        self.names[name] = record
        return name

    def pin(self, name, digest):
        rows = [row for row in self.catalog.rows if row["sha256"] == digest]
        require(len(rows) == 1, "Missing/ambiguous explicitly cataloged pinned dependency: " + name)
        return self.bind(name, rows[0]["origin_path"], "independent_review_tool")

    def identity_alias(self, name, reference):
        record = self.names[name]
        require(type(reference.get("bytes")) is int and all(reference[key] == record[key] for key in ("bytes", "sha256")), "Explicit original reference alias bytes differ: " + name)
        alias = origin_path(reference["path"])
        if alias != record["origin_path"] and alias not in record["origin_aliases"]:
            record["origin_aliases"].append(alias)


def build(catalog_value, raw_origin, terminal_origin, source_tree):
    catalog = Catalog(catalog_value)
    b = Builder(catalog)
    raw, terminal = catalog.json(raw_origin), catalog.json(terminal_origin)
    require(raw.get("kind") == REVIEW.RAW_KIND and raw.get("status") == REVIEW.RAW_STATUS and raw.get("failure") is None and raw.get("experiment_scope") == REVIEW.EXPERIMENT_SCOPE and raw.get("R") == raw.get("client_C") == REVIEW.R and raw.get("phase") == "pressure", "Only completed actual controlled190 point may request140 review")
    require(terminal.get("kind") == REVIEW.EXECUTION_KIND and terminal.get("status") == "completed_pending_independent_raw_review" and terminal.get("failure") is None and len(terminal.get("points", [])) == 9, "Complete original controlled9 terminal required")
    plan = catalog.json(raw["plan_identity"])
    REVIEW.PRODUCER.validate_plan(plan)
    point = REVIEW.validate_controlled_point(raw["plan_point"])
    require(any(reference["sha256"] == catalog.row(raw_origin)["sha256"] for reference in terminal["points"]), "Original terminal does not include this actual point")
    for name, ref in (("raw_point", raw_origin), ("plan", raw["plan_identity"]), ("execution_terminal", terminal_origin), ("root_authorization", terminal["root_authorization"])):
        b.bind(name, ref)
    auth = catalog.json(terminal["root_authorization"])
    for i, ref in enumerate(terminal["points"]):
        b.bind(f"terminal-controlled-point-{i}", ref)
    for name, ref in (
        ("stage", point["stage_identity"]), ("server_info", raw["actual_server_info"]),
        ("client_terminal", raw["client_terminal"]), ("numeric_capture", raw["numeric_capture"]),
        ("native_trace", raw["native_trace"]), ("Graph_sidecar", raw["Graph_sidecar"]),
        ("staging_sidecar", raw["staging_observer"]), ("native_output", raw["native_output"]),
        ("before_HTTP", raw["before_HTTP"]), ("old_reference", plan["reference_identity"]),
        ("samecap_reference", plan["samecap_reference_identity"]), ("allocation_review", plan["same_R_allocation_review"]),
        ("R14_prerequisite", plan["R14_prerequisite"]), ("input_dataset", plan["input_json"]),
        ("model_config", plan["model_config"]), ("model_config_copy", plan["model_config_copy"]),
        ("plan_sampling_API_probe", plan["sampling_API_probe"]), ("controlled_cohort_runner", plan["runner"]),
        ("controlled_cohort_contract", plan["contract_tool"]),
    ):
        b.bind(name, ref)
    b.bind("prestart", str(PurePosixPath(point["destination"]) / "prestart041.json"))
    for name in ("owned_startproof", "owned_teardown", "owned_teardown_observations"):
        b.bind(name, raw[name])
    external_origin = str(PurePosixPath(raw["numeric_capture"]["path"]).parent / "external-native-configuration.json")
    external = catalog.json(external_origin)
    b.bind("numeric_external_config", external_origin)
    b.bind("actual_stream_mode", external["actual_stream_mode"])
    b.bind("client_sampling_API_probe", external["source_sampling_API_probe"])
    for category, prefix in (("sampling_dependencies", "sampling"), ("native_metadata_dependencies", "native_metadata"), ("controlled_cohort_dependencies", "controlled_cohort")):
        deps = plan[category]
        b.bind(prefix + "_freeze" if prefix != "controlled_cohort" else "controlled_cohort_CPU_freeze", deps["freeze"], "independent_review_tool")
        b.bind(prefix + "_Linux_CPU_custody", deps["Linux_CPU"], "independent_review_tool")
        for i, reference in enumerate(deps["tools"].values()):
            b.bind(prefix + f"-CPU-tool-{i}", reference, "independent_review_tool")
        receipt = catalog.json(deps["Linux_CPU"])
        if category == "controlled_cohort_dependencies":
            b.identity_alias("controlled_cohort_CPU_freeze", receipt["expected_freeze"])
            for i, ref in enumerate(receipt["raw_files"]):
                b.bind(f"controlled-cohort-original-CPU-raw-{i}", ref, "independent_review_tool")
    for name, key in (("Graph_observer_identity", "original_Graph031_identity"), ("staging_observer_identity", "identity"), ("staging_observer_tool", "observer")):
        b.bind(name, plan["staging_observer_dependencies"][key], "independent_review_tool")
    for key, logical in REVIEW.REFERENCE_KEYS.items():
        b.bind(logical, plan["samecap_reference_dependencies"][key])
    original184 = catalog.json(plan["samecap_reference_dependencies"]["independent_review"])
    for key, logical in (("single_original152_rawpoint", "samecap_reference_rawpoint"), ("original_native_capture", "samecap_reference_capture"), ("original_before_HTTP", "samecap_reference_before_HTTP"), ("native_output", "samecap_reference_native_output"), ("untouched_reference", "old_reference")):
        b.identity_alias(logical, original184[key])
    old = catalog.json(plan["reference_identity"])
    b.bind("old_reference_original_round", old["original_raw_round"])
    b.bind("old_reference_before_HTTP", old["original_before_HTTP_binding"]["before_HTTP"])
    b.bind("old_reference_response_binding", old["original_before_HTTP_binding"]["binding"])
    prerequisite = catalog.json(plan["R14_prerequisite"])
    for name in REVIEW.C.PREREQUISITE_PINS:
        b.bind(name, prerequisite[name], "independent_review_tool")
    for name, digest in REVIEW.RAW.TOOLS.items():
        b.pin(name, digest)
    for name, path in REVIEW.DEPENDENCIES.items():
        if name in b.names:
            require(all(b.names[name][key] == REVIEW.RAW.identity(path)[key] for key in ("bytes", "sha256")), "Explicit producer contract differs from local independent dependency")
        else:
            b.pin(name, REVIEW.RAW.identity(path)["sha256"])
    require(auth.get("experiment_scope") == REVIEW.EXPERIMENT_SCOPE and auth.get("controlled_samecap_nine_points_only") is True, "Missing fresh controlled root authorization")
    request = {"kind": REVIEW.REQUEST_KIND, "GPU_model_measurement": True, "synthetic_CPU_fixture": False, "R": REVIEW.R, "source_tree": str(source_tree), "artifact_bindings": b.bindings}
    REVIEW.validate_request(request)
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--raw-point-origin", required=True)
    parser.add_argument("--terminal-origin", required=True)
    parser.add_argument("--source-tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = build(REVIEW.RAW.decode_json(args.catalog.read_text(encoding="utf-8")), args.raw_point_origin, args.terminal_origin, args.source_tree)
    REVIEW.C.write_new(args.output, request)
    print(json.dumps({"request": REVIEW.RAW.identity(args.output), "status": "built_pending_actual_controlled140_replay", "GPU_started": False, "accepted_points": 0}, allow_nan=False))


if __name__ == "__main__":
    main()
