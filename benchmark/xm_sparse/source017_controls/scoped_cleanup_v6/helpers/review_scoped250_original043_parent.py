"""Reopen the three original043 reference files against pinned old048 custody."""
import json
from pathlib import Path
import source017_scoped_cleanup_controlled_review244 as R

E = Path(__file__).resolve().parent.parent
sealpath = E / "r14q043-custody001/raw/source017-localQKV037-R14-B14-control043-001-seal048.json"
seal_identity = R.RAW.identity(sealpath)
R.require(seal_identity["bytes"] == 544762 and seal_identity["sha256"] == "e3ecdab1202d26e9dd45e7489e09b8b984ac5dd73057a0e64f7b5e4e98db9b7a", "Out-of-band original048 seal bytes changed")
seal = R.RAW.decode_json(sealpath.read_text(encoding="utf-8"))
inventory = {row["path"]: row for row in seal["files"]}
custody_path = E / "r14q043-custody001/local-verification.json"
custody = R.RAW.decode_json(custody_path.read_text(encoding="utf-8"))
R.require(custody["status"] == "passed_byte_custody" and custody["seal"] == seal_identity and custody["all_payload_sizes_and_SHA_match"] is True and custody["archive"]["bytes"] == 764624287 and custody["archive"]["sha256"] == "a9e324abb985f8f76b76510dd65d467c2ff855ac1d1be19d8352bead87489dd7", "Original050 D048 custody differs")
request_path = E / "review250-002/R14-Graph-controlled-samecap79104-repeat0-baseline-request245.json"
request = R.RAW.decode_json(request_path.read_text(encoding="utf-8"))
names = {"old_reference_original_round", "old_reference_before_HTTP", "old_reference_response_binding"}
selected = [row for row in request["artifact_bindings"] if row["name"] in names]
R.require({row["name"] for row in selected} == names and len(selected) == 3, "Exactly three original043 reference files required")
checked = []
for row in selected:
    R.require(row["origin_path"].startswith("/results/results/localQKV037-R14-B14-control043-001/"), "Original043 address domain changed")
    relative = row["origin_path"][len("/results/"):]
    original = E / "r14q043-custody001/raw" / relative
    actual = R.RAW.identity(original)
    R.require(original == Path(row["path"]) and relative in inventory and all(actual[k] == row[k] == inventory[relative][k] for k in ("bytes", "sha256")), "Original043 full file identity differs from048 and245")
    checked.append({"name": row["name"], "actual_original": actual, "original_Linux_origin": row["origin_path"], "pinned048_member": relative})
result = {"kind": "scoped250_original043_prior048_reference_closure_independent003_v1", "status": "passed_three_original043_files_against_out_of_band048_seal", "helper": R.RAW.identity(__file__), "pinned048_seal": seal_identity, "old050_D_custody": R.RAW.identity(custody_path), "new245_request": R.RAW.identity(request_path), "additional_original_reference_files": checked, "new249_transport_scope": "530 payload including seal plus 2176 canonical files are new-package custody; these three exact043 files are reopened separately from old D048 custody and explicitly bound in every245 request", "GPU_started": False, "raw_modified": False, "fresh9_accepted_by_this_parent_custody_review": False}
output = E / "review250-original043-closure003.json"
R.ORIGINAL.C.write_new(output, result)
print(json.dumps({"status": result["status"], "receipt": R.RAW.identity(output)}, allow_nan=False))
