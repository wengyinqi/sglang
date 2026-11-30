# Frozen capacity review and report interfaces

This directory preserves the historical 042/043 v2 tools and CPU evidence
byte for byte. It adds no model runtime change. Its frozen runtime remains
source017, commit `3ca21f0089b30e13b254491f2b086f073ad11f10`; the current
checkout cannot replace that archived source.

Windows and Linux each passed 82 CPU methods. Independent D custody068
checked 37 remote/D files and the removed Linux container. The original
064 host postprocessing failure remains preserved beside the successful
066 run. These are tool checks, not measured capacity or GPU performance.
The frozen ready069 receipt records zero accepted capacity points.

These tools are historical, not the current acceptance path. The first real
pressure060 point failed before its workload: registered cache plus backend
exceeded the unchanged 8 GiB ceiling by 2,375,950 bytes. Source017 allocates
one additional 64-token KV padding page; the automatic capacity estimate did
not reserve its full cost. The failed raw evidence remains failed.

The actual ownership evidence also exposed a schema mismatch in 042: its
compact leader probe contains `/proc/stat`, while the full owned-group member
contains status, command and cgroup bytes. 042 incorrectly requires the full
member fields on the compact probe. A new physical-cap protocol preserves the
original raw schema and joins their stable process identities. Do not use the
old 042 as a substitute for that new strict reviewer.

The historical invocation is
`helpers/source017_capacity_raw_review042.py --request <request.json>
--output <fresh-review.json>` for a real R14/C14 pressure point. The request
must satisfy `source017-capacity-raw-review-request-v2-schema053.json` and
bind complete original control, QKV metadata, pressure SSE/numerics,
native/Graph traces, budgets, process ownership and source/tool identities.
Pressure060 remains frozen failure evidence. The new path separately validates
fresh, explicit physical-cap allocations before any pressure run; it retains
the same source, recipes, 8 GiB budgets, numerical thresholds, Graph, NoPD and
NUMA gates. Historical pressure041/052/060 are not retry alternatives. No CLI
option admits CPU fixtures as measurements.

Use `helpers/source017_capacity_report_append043.py --review <review.json>
--output <fresh-append-manifest.json>` after strict raw acceptance. It
preserves the sealed ready022 report base and does not itself merge PDFs.
The pending043 JSON is a template. R15/16/17 design065 is a design only;
those stages require a new protocol, same-R reference/calibration and a
separately reviewed launch plan.

The original relative layout is retained: helpers one level below the
evidence root, schemas and the sealed ready022 JSON at that root. CPU tests
also require the external historical fixture tree
`r14q037-custody001/raw/results/localQKV037-R14-B14-control001/`.
Restore its 19 frozen files from the preserved evidence package, retaining
their identities and original paths; these roughly 23.5 MB fixtures and the
source archive are not duplicated in Git. Evidence JSON keeps its original
D/Linux paths unchanged. Copying this directory alone does not supply the
external fixtures, model, frozen source or report PDF.

The 8 GiB ceiling concerns registered cache plus backend at the observed
points. Unknown active-phase, allocator, Graph-private and NVML peaks stay
unknown. HTTP TBT, TTFT, close-based TPOT and full NoPD throughput are
recomputed from raw monotonic clocks. LP-enabled pressure results are not
pooled with earlier text-only B4 results. Subtracting measured prefill time
still retains admission, queue, host and HTTP tail effects.

See `source017-capacity042-043-v2-interface067.md` for the full invocation
and provenance requirements. `frozen-delivery.json` lists every copied
file's bytes and SHA256; inherited Git attributes preserve those bytes.
