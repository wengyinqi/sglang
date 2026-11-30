"""CPU-only exact-origin catalog and strict244 replay of completed fresh239.

No SSH, Docker, GPU, model, or benchmark is started here. Every extra alias is
joined to a restored/registered original by full byte count and SHA256. Frozen
244/245 and every runtime raw file remain untouched.
"""
import argparse
import gc
import json
from pathlib import Path, PurePosixPath

import source017_scoped_cleanup_controlled_review244 as R
import source017_scoped_cleanup_request_builder245 as B

E = Path(__file__).resolve().parent.parent
HOST = "/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001"
STEM = "scoped-samecap227-R14-execution239-001"
RAW = E / "c227-249/raw"
SOURCE = Path(r"D:\skyler\source-xm017-capacity054")
PLAN = "/results/results/scoped-samecap227-R14-prepare228-001/extension231/scoped-cleanup-control-plan230.json"
NATIVE = "/results/results/scoped-samecap227-R14-prepare228-001/prepared/controlled-samecap-campaign-execution-terminal190.json"
OUTER = HOST + "/" + STEM + ".json"
CHECKER_SHA = "554381222896aa8c17ffb9063322bf5910b7dbd3796cd8133fb9b31f9ba4d691"
BUILDER_SHA = "67ba88ca1a75d47aa494df368f62e53c15a29bb5eacb6be2831db285ced9a55d"


def read(path):
    return R.RAW.decode_json(Path(path).read_text(encoding="utf-8"))


def refs(value):
    if isinstance(value, dict):
        if {"path", "bytes", "sha256"} <= set(value):
            yield value
        else:
            for child in value.values():
                yield from refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from refs(child)


class Registry:
    """Exact identity joins only; never locate an original by filesystem search."""
    def __init__(self):
        self.rows, self.origins, self.verified, self.documents = {}, {}, {}, []
        self.join_count = 0
        self.ambiguous_CPU_aliases = {}
        self.unregistered_embedded_identities = set()

    def add(self, reference, origins=()):
        path = R.ORIGINAL.evidence_path(reference["path"])
        R.require(path.is_file() and not path.is_symlink(), "Registered original is not a regular file: " + str(path))
        if str(path) not in self.verified:
            self.verified[str(path)] = R.RAW.identity(path)
        actual = self.verified[str(path)]
        R.require(type(reference.get("bytes")) is int and all(actual[k] == reference[k] for k in ("path", "bytes", "sha256")), "Registered original bytes differ: " + str(path))
        key = (actual["bytes"], actual["sha256"])
        if key not in self.rows:
            self.rows[key] = {**actual, "origin_path": str(path), "origin_aliases": []}
            if path.suffix == ".json":
                self.documents.append(path)
        self.alias(key, [str(path), *origins])
        return key

    def alias(self, key, origins):
        R.require(key in self.rows, "Alias lacks a registered original identity")
        row = self.rows[key]
        for origin in origins:
            B.OLD.origin_path(origin)
            old = self.origins.get(origin)
            if origin.startswith(("/out/", "/evidence/")) and (origin in self.ambiguous_CPU_aliases or old is not None and old != key):
                # Several historical CPU containers used the same /out name.
                # A Catalog cannot represent such an unqualified address.
                # Omit it entirely; a required one will fail in frozen245.
                # Keep both identities explicitly in the diagnostic ledger.
                collision = self.ambiguous_CPU_aliases.setdefault(origin, set())
                collision.add(key)
                if old is not None:
                    collision.add(old)
                    self.origins.pop(origin)
                    self.rows[old]["origin_aliases"].remove(origin)
                continue
            R.require(old is None or old == key, "Ambiguous registered original alias: " + origin)
            self.origins[origin] = key
            if origin != row["origin_path"] and origin not in row["origin_aliases"]:
                row["origin_aliases"].append(origin)

    def embedded(self, reference):
        key = (reference["bytes"], reference["sha256"])
        origin = reference["path"]
        # Source/archive inventories also contain relative member names. They
        # are not address domains and cannot become an absolute origin alias.
        if not isinstance(origin, str) or not (origin.startswith("/") or origin.startswith(("D:\\", "d:\\", "D:/", "d:/"))):
            return
        original043_prefix = "/results/results/localQKV037-R14-B14-control043-001/"
        if key not in self.rows and origin.startswith(original043_prefix):
            # Original067 stores exact043 before-HTTP/round/binding identities.
            # These are older independent D048 custody originals, outside249.
            # Project only this fixed registered namespace, never search files.
            path = E / "r14q043-custody001/raw/results/localQKV037-R14-B14-control043-001" / origin[len(original043_prefix):]
            actual = R.RAW.identity(path)
            R.require(all(actual[k] == reference[k] for k in ("bytes", "sha256")), "Original043 explicit D048 custody projection differs")
            key = self.add(actual, [origin])
        if key not in self.rows and origin.startswith(("D:", "d:")):
            path = Path(origin)
            # A saved artifact may point directly to an older D custody file.
            # Its exact, absolute path and full identity are reopened; no search.
            if path.is_relative_to(E) and path.is_file():
                actual = R.RAW.identity(path)
                if all(actual[k] == reference[k] for k in ("path", "bytes", "sha256")):
                    key = self.add(reference)
        if key in self.rows:
            self.alias(key, [origin])
            self.join_count += 1
        else:
            # The archive includes historical failure/fixture documents whose
            # dependencies need not be part of this experiment. Do not invent
            # an alias. Frozen245 rejects any absent identity it actually needs.
            self.unregistered_embedded_identities.add((origin, reference["bytes"], reference["sha256"]))

    def close_registered_documents(self):
        index = 0
        while index < len(self.documents):
            document = self.documents[index]
            index += 1
            for reference in refs(read(document)):
                self.embedded(reference)

    def value(self):
        rows = list(self.rows.values())
        for row in rows:
            row["origin_aliases"] = sorted(row["origin_aliases"])
        return {"kind": "source017_restored_origin_catalog_v1", "artifacts": rows}


def completed_originals(expected_bytes, expected_sha256):
    R.require(R.RAW.identity(Path(R.__file__))["sha256"] == CHECKER_SHA and R.RAW.identity(Path(B.__file__))["sha256"] == BUILDER_SHA, "Frozen244/245 bytes changed")
    receipt_path = E / "scoped-samecap227-239-D-custody249.json"
    receipt_identity = R.RAW.identity(receipt_path)
    R.require(receipt_identity["bytes"] == expected_bytes and receipt_identity["sha256"] == expected_sha256, "Out-of-band actual249 receipt bytes/SHA differ")
    receipt = read(receipt_path)
    R.require(receipt["kind"] == "source017_scoped227_original248_D_restore249_v1" and receipt["status"] == "passed_exact_D_original249_custody_pending_independent244_review" and receipt["D_restored_root"] == str(RAW), "Actual249 exact restoration receipt required")
    R.require(receipt["executed_points"] == 9 and receipt["original190_native_status"] == "completed_pending_independent_raw_review" and receipt["original_returncode"] == 0 and receipt["new_GPU_execution"] is receipt["original_raw_or_status_modified"] is False and receipt["old190_failed_unchanged"] is True, "Only complete original fresh9 can enter250")
    outer = read(RAW / (STEM + ".json"))
    native = read(RAW / "results/scoped-samecap227-R14-prepare228-001/prepared/controlled-samecap-campaign-execution-terminal190.json")
    R.require(native["status"] == "completed_pending_independent_raw_review" and native["failure"] is None and len(native["points"]) == 9 and outer["returncode"] == 0 and native["points"] == receipt["original_owned_rawpoints"], "Completed249 native/outer9 exact join differs")
    R.require(R.RAW.identity(receipt["seal248"]["path"]) == receipt["seal248"], "Actual248 seal bytes differ from249 receipt")
    seal = read(receipt["seal248"]["path"])
    R.require(seal["executed_points"] == 9 and seal["terminal_GPUempty"] is seal["terminal_dockerempty"] is True and seal["original_raw_or_status_modified"] is False, "Actual completed248 seal required")
    return receipt, seal, outer, native


def catalog(receipt, seal):
    registry = Registry()
    for origin, reference in receipt["Linux_origin_to_D_exact_mapping"].items():
        registry.add(reference, [origin])
        if origin.startswith(HOST + "/"):
            relative = origin[len(HOST) + 1:]
            registry.alias((reference["bytes"], reference["sha256"]), ["/results/" + relative])
            if relative.startswith("source-017/"):
                registry.alias((reference["bytes"], reference["sha256"]), ["/opt/mpu/ci-stage01/source/" + relative[len("source-017/"):]])
    # Seal248 reopened these explicit aliases in their actual CPU namespace.
    # The same file may appear in several namespaces; conflicting names fail.
    mapping = receipt["Linux_origin_to_D_exact_mapping"]
    for item in seal["registered_origins_reopened"]:
        host = item["sealed_host_identity"]
        R.require(host["path"] in mapping, "Registered248 host origin absent from249 exact mapping")
        local = mapping[host["path"]]
        R.require(all(host[k] == local[k] == item["original_identity"][k] for k in ("bytes", "sha256")), "Registered248 alias full identity differs")
        registry.alias((local["bytes"], local["sha256"]), [item["original_identity"]["path"]])
    d232 = read(E / "scoped-samecap227-CPUprepare228-plan231-D-custody232.json")
    for origin, reference in d232["checked_origins"].items():
        registry.add(reference, [origin])
    for name in ("native190_plan", "scoped230_plan", "hostCPU229"):
        registry.add(d232[name])
    d223path = E / "scoped-cleanup215-Linux-CPU217002-D-custody223.json"
    d223 = read(d223path)
    registry.add(R.RAW.identity(d223path))
    for reference in [d223["host218"], d223["CPU217"], *d223["original_inputs"], *d223["original_outputs"]]:
        registry.add(reference)
    cpu217 = read(d223["CPU217"]["path"])
    for reference in cpu217["raw_output_files"]:
        R.require(reference["path"].startswith("/out/"), "Actual217 output namespace differs")
        original = R.RAW.identity(Path(d223["D_raw_root"]) / reference["path"][len("/out/"):])
        R.require(all(original[k] == reference[k] for k in ("bytes", "sha256")), "Actual217 output projection differs")
        registry.add(original, [reference["path"]])
    d226path = E / "scoped-model-cleanup-only225-D-custody226.json"
    d226 = read(d226path)
    registry.add(R.RAW.identity(d226path))
    for reference in d226["advice_payloads"]:
        registry.add(reference)
    for path in R.DEPENDENCIES.values():
        registry.add(R.RAW.identity(path))
    registry.close_registered_documents()
    value = registry.value()
    # The standard frozen141 Catalog verifies all actual identities again.
    B.OLD.Catalog(value)
    omitted = {origin: [{"bytes": key[0], "sha256": key[1]} for key in sorted(keys)] for origin, keys in sorted(registry.ambiguous_CPU_aliases.items())}
    return value, {"registered_unique_identities": len(registry.rows), "verified_explicit_files": len(registry.verified), "explicit_aliases": len(registry.origins), "embedded_exact_identity_joins": registry.join_count, "unqualified_ambiguous_historical_CPU_aliases_omitted": omitted, "historical_embedded_identities_without_registered_alias": len(registry.unregistered_embedded_identities)}


def primary_role_precedence(request):
    """Make shared path aliases resolve to two declared primary logical roles.

    Frozen140 RawReader resolves a repeated path alias to its last logical row.
    The following operation changes only order, after proving all overlapping
    aliases identify exactly the same actual D path, size, and content SHA.
    No row, role, origin, or identity is removed or rewritten.
    """
    rows = request["artifact_bindings"]
    names = {row["name"]: row for row in rows}
    R.require(len(names) == len(rows), "Duplicate original logical binding")
    primary = ("cleanup_worker214", "cleanup_model_FD_binding")
    def aliases(row):
        return {row["name"], row["path"], row["origin_path"], *row.get("origin_aliases", [])}
    groups = {}
    for name in primary:
        R.require(name in names, "Missing primary cleanup role")
        main = names[name]
        touched = []
        for row in rows:
            common = aliases(main) & aliases(row)
            if common:
                R.require(all(row[key] == main[key] for key in ("path", "bytes", "sha256")), "Primary alias overlaps a different actual file identity: " + name)
                touched.append({"logical_name": row["name"], "role": row["role"], "path": row["path"], "bytes": row["bytes"], "sha256": row["sha256"], "shared_aliases": sorted(common)})
        groups[name] = touched
    ordered = sorted(rows, key=lambda row: row["name"] in primary)
    before = R.RAW.typed_digest(sorted(rows, key=lambda row: row["name"]))
    after = R.RAW.typed_digest(sorted(ordered, key=lambda row: row["name"]))
    R.require(before == after, "Binding order projection changed a row/role/origin/identity")
    result = {**request, "artifact_bindings": ordered}
    R.validate_request(result)
    proof = {"kind": "scoped250_exact_primary_role_binding_precedence_v1", "status": "passed_order_only_projection_all_rows_exact", "rule": "Exact primary cleanup_worker214 and cleanup_model_FD_binding rows occur last after every overlapping alias has identical actual D path/bytes/SHA; all rows, roles and original aliases remain present", "before_sorted_complete_rows_sha256": before, "after_sorted_complete_rows_sha256": after, "all_name_path_bytes_SHA_multiset_exact": True, "all_complete_rows_roles_origins_exact": True, "primary_alias_groups": groups, "source_or_runtime_raw_modified": False, "GPU_started": False}
    return result, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--custody249-bytes", type=int, required=True)
    parser.add_argument("--custody249-sha256", required=True)
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()
    R.require(args.output_root.is_absolute() and args.output_root.is_relative_to(E) and not args.output_root.exists(), "Fresh250 output directory under D evidence required")
    receipt, seal, outer, native = completed_originals(args.custody249_bytes, args.custody249_sha256)
    value, counts = catalog(receipt, seal)
    args.output_root.mkdir()
    catalog_path = args.output_root / "explicit-origin-catalog250.json"
    R.ORIGINAL.C.write_new(catalog_path, value)
    print(json.dumps({"status": "completed_original9_exact_catalog_pending244_replay", "catalog": R.RAW.identity(catalog_path), **counts, "GPU_started": False}), flush=True)
    if args.catalog_only:
        return
    catalog_reader = B.OLD.Catalog(value)
    wrapper_origin = outer["wrapper_terminal"]["path"]
    reviewed, precedence = [], []
    for original in native["points"]:
        raw = catalog_reader.json(original)
        case = raw["plan_point"]["case_id"]
        request_path = args.output_root / (case + "-request245.json")
        review_path = args.output_root / (case + "-strict244.json")
        try:
            request = B.build(value, original["path"], NATIVE, SOURCE, PLAN, wrapper_origin, OUTER)
            request, proof = primary_role_precedence(request)
            proof_path = args.output_root / (case + "-binding-precedence250.json")
            R.ORIGINAL.C.write_new(proof_path, proof)
            precedence.append(R.RAW.identity(proof_path))
            R.ORIGINAL.C.write_new(request_path, request)
            checked = R.review(request, request_path=request_path)
            R.ORIGINAL.C.write_new(review_path, checked)
        except Exception as exc:
            failure = {"kind": "scoped249_independent250_attempt_failure_v1", "status": "failed_closed_pending_analysis", "case_id": case, "failure": type(exc).__name__ + ": " + str(exc), "completed_strict_reviews": reviewed, "new_GPU_execution": False, "runtime_raw_modified": False, "old190_failed_unchanged": True}
            R.ORIGINAL.C.write_new(args.output_root / "failure250.json", failure)
            raise
        reviewed.append(R.RAW.identity(review_path))
        print(json.dumps({"case_id": case, "status": checked["status"], "review": reviewed[-1], "reviewed_points": len(reviewed), "GPU_started": False}), flush=True)
        gc.collect()
    manifest = R.build_manifest([Path(row["path"]) for row in reviewed])
    manifest_path = args.output_root / "ninepoint-manifest244.json"
    R.ORIGINAL.C.write_new(manifest_path, manifest)
    final = {"kind": "scoped249_full_ninepoint_independent250_receipt_v1", "status": "passed_all9_strict244_full_raw_replay", "helper250": R.RAW.identity(__file__), "reviewer244": R.RAW.identity(R.__file__), "builder245": R.RAW.identity(B.__file__), "restoration249": R.RAW.identity(E / "scoped-samecap227-239-D-custody249.json"), "catalog": R.RAW.identity(catalog_path), "manifest": R.RAW.identity(manifest_path), "strict_reviews": reviewed, "exact_order_only_primary_role_precedence_proofs": precedence, "additional_original043_reference_custody": R.RAW.identity(E / "review250-original043-closure003.json"), **counts, "accepted_controlled_points": 9, "accepted_dynamic_NoPD_points": 0, "capacity_result": False, "MPU_P2P_proof": False, "new_GPU_execution": False, "runtime_raw_modified": False, "old190_failed_unchanged": True}
    R.ORIGINAL.C.write_new(args.output_root / "receipt250.json", final)
    print(json.dumps(final, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
