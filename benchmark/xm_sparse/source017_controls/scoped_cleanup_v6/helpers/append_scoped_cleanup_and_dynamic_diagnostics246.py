"""Append two evidence-bound pages AFTER a real, complete nine-point195 report.

Successor246 binds explicitly frozen244/245 and the independent214 CPU review.
Original240 is unchanged. No fixture rendering, GPU/model execution, original
PDF edits or implicit acceptance of failed190. Root performs final visual QA.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape
import render_source017_controlled_append195 as R195

E = Path(__file__).resolve().parent.parent
REVIEWER_NAME = "source017_scoped_cleanup_controlled_review244.py"
REVIEWER_SHA = "554381222896aa8c17ffb9063322bf5910b7dbd3796cd8133fb9b31f9ba4d691"
REQUEST_BUILDER_NAME = "source017_scoped_cleanup_request_builder245.py"
REQUEST_BUILDER_SHA = "67ba88ca1a75d47aa494df368f62e53c15a29bb5eacb6be2831db285ced9a55d"
PINS = {
    "failed190_summary004": (E / "controlled190-failed207-diagnostic-summary004.json", "0a5591845dcf71cc84cecf1be0796c4da0fbe862f8197cb3f7708fa47bee7723"),
    "cleanup_only_D226": (E / "scoped-model-cleanup-only225-D-custody226.json", "1479450b2a1d305e68d1936a092e163306474989fda439ff12b7e3f4b286b50b"),
    "dynamic214_Windows84": (E / "same-trajectory214-CPU001/CPU-receipt214.json", "4671078fbf320cc01f8c8dc9a06d64da103aa3d00162356eeb34c598f6e983e9"),
    "dynamic214_Linux84": (E / "same-trajectory214-Linux-CPU001-custody/Linux-CPU001-D-custody.json", "bf5414c6dbe774f9f262d2f3885600824a0ef96b49c92a0d3bb6591438a845a1"),
    "dynamic214_resource": (E / "same-trajectory214-resource-and-R4-review001.json", "534142d6bbbb946ff220dd56c651c9f15bc0cf787077bf80af83c663939b986b"),
    "dynamic214_independent": (E / "same-trajectory214-independent-CPU-Linux-R4-review001.json", "60200deb30d466e492a19da5fb9bb645e277ce59ae9186972578009b74d5a942"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(path):
    path = Path(path); sha = hashlib.sha256(); size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block); size += len(block)
    return {"path": str(path.resolve()), "bytes": size, "sha256": sha.hexdigest()}


def checked(record):
    actual = identity(record["path"])
    require(all(actual[k] == record[k] for k in ("bytes", "sha256")), "Changed actual report/evidence: " + record["path"])
    return actual


def strict_generation_header(value):
    require(value.get("kind") == "source017_controlled_samecap_report_generated_pending_visual_QA_v1" and value.get("status") == "pending_visual_QA", "Only actual195 generated report accepted")
    require(value.get("synthetic_CPU_fixture", False) is False and value.get("controlled_points") == 9 and value.get("original_raw_replayed_by_manifest_validator") is True, "Incomplete/fixture nine-point195 generation rejected")
    require(value.get("source_commit") == R195.SOURCE and value.get("base_pages_preserved") == 97 and value.get("dynamic_NoPD_accepted_points") == 0 and value.get("capacity_result") is False and value.get("MPU_P2P_proof") is False, "Changed195 source/scope/base rejected")
    return value



def validate_reviewer_binding(record, explicit_sha):
    require(len(REVIEWER_SHA) == 64 and explicit_sha == REVIEWER_SHA and record.get("sha256") == REVIEWER_SHA and Path(record.get("path", "")).name == REVIEWER_NAME, "Explicit frozen244 reviewer name/SHA required; old218 is not accepted")
    return record


def validate_request_builder_record(record):
    require(len(REQUEST_BUILDER_SHA) == 64 and record.get("sha256") == REQUEST_BUILDER_SHA and Path(record.get("path", "")).name == REQUEST_BUILDER_NAME, "Frozen245 request-builder name/SHA required; old219 is not accepted")
    return record


def validate_independent214(value, refs, resource):
    require(value["kind"] == "independent_same_trajectory214_CPU_Linux_R4_resource_review001_v1" and value["status"] == "passed_independent_frozen_CPU_only_review" and value["source_files_verified_live"] == 5251 and value["helper_files_verified_live"] == 14 and value["Windows_original_test_methods"] == value["Linux_original_test_methods"] == 84 and value["Linux_actual_owned_CPU_exit0_removed"] is True and value["Linux_R4_semantics_exact_after_explicit_origin_aliases_only"] is True, "Independent214 CPU source/actual Linux/R4 scope differs")
    for key in ("GPU_execution", "model_execution", "real_model_numerical_proof", "full_model_greedy_proof", "performance_result", "capacity_result", "MPU_P2P_proof"):
        require(value[key] is False, "Independent214 CPU review cannot promote GPU/model/performance scope: " + key)
    require(set(value["originals"]) == {"Windows_CPU", "Linux_D_custody", "resource_R4"}, "Independent214 exact original identities required")
    for key, name in (("Windows_CPU", "dynamic214_Windows84"), ("Linux_D_custody", "dynamic214_Linux84"), ("resource_R4", "dynamic214_resource")):
        record = value["originals"][key]; checked(record)
        require(all(record[k] == refs[name][k] for k in ("bytes", "sha256")), "Independent214 original receipt/resource identity differs: " + key)
    checked(value["source_inventory"]); checked(value["helper"])
    require(value["raw_payload_R4_bytes"] == resource["raw_payload_uncompressed_exact_shape_bytes"] and value["offline_history_R4_bytes"] == resource["independent_offline_backing_bytes"] and value["offline_required_NUMA1_bytes"] == 20065157120 and value["recommended_server_and_D_peak_bytes"] == 64424509440, "Independent214 exact R4 resource arithmetic differs")
    synthetic = value["synthetic_single_layer_raw_replay"]
    require(value["synthetic_single_layer_resource_gate_disabled_for_CPU_fixture_only"] is True and synthetic["kind"] == "source017_independent_streaming_raw_attention214_v1" and synthetic["status"] == "passed_independent_full_raw_attention214" and synthetic["recipe"]["layers"] == [0] and synthetic["recipe"]["decode_ordinals"] == 1 and synthetic["actual_request_layer_steps"] == 1 and synthetic["actual_QKV_output_bytes_replayed"] is True and synthetic["actual_hot_KV_and_backing_bounds_sha_independently_rebuilt"] is True and synthetic["actual_original_trajectory_bound"] is False and synthetic["actual_trajectory"] is None and synthetic["actual_prefetch_score_buffer_direct_equality"] is False and synthetic["GPU_flags_used_as_proof"] is False and synthetic["full_model_greedy_proof"] is synthetic["performance_result"] is synthetic["capacity_result"] is synthetic["MPU_P2P_proof"] is False, "Independent synthetic one-layer214 replay cannot become actual GPU/model evidence")
    return value


def load_evidence():
    values, refs = {}, {}
    for name, (path, sha) in PINS.items():
        actual = identity(path); require(actual["sha256"] == sha, "Frozen supplementary evidence changed: " + name)
        values[name], refs[name] = R195.read(path), actual
    failed = values["failed190_summary004"]
    require(failed["kind"] == "source017_failed_controlled190_seven_point_diagnostic_summary004" and failed["executed_points"] == len(failed["points"]) == 7 and failed["planned_points"] == 9 and failed["points8_and9_started"] is False and failed["accepted_controlled_campaign_points"] == 0 and failed["point7_original_owned_resource_gate_failed"] is True and failed["ninepoint_success_manifest"] is False and failed["raw_modified"] is False, "Original failed190 scope changed")
    for point in failed["points"]:
        require(point["all14x512_greedy_IDs_exact"] is True and point["samecap173_max_abs_LP_error"] <= .02 and point["original067_max_abs_LP_error"] <= .02 and point["maximum_measured_cache_plus_backend_bytes"] <= 8 * 2**30, "Seven-point numeric/budget diagnostic changed")
    last = failed["points"][-1]["owned_resource_and_timeout_diagnostic"]
    require(last["original_status"] == "failed_teardown" and last["last_NUMA_status"] == "failed_preflight" and last["maximum_seconds"] == 60 and last["late_success_accepted"] is False and last["frozen_minimum_bytes"] == 90566688768 and last["last_allowed_NUMA_available_bytes"] < last["frozen_minimum_bytes"], "Original60 NUMA failure cannot be retroactively accepted")
    clean = values["cleanup_only_D226"]
    require(clean["kind"] == "independent_model_cleanup_only225_Dcustody226_v1" and clean["status"] == "passed_exact_D_independent_cleanup_only_provenance" and clean["explicit_files"] == 16 and clean["before_cache_bytes"] == 61066612736 and clean["after_cache_bytes"] == 0 and clean["before_NUMA_available"] == 84655579136 and clean["after_NUMA_available"] == 128426688512 and clean["unchanged_minimum"] == 90566688768 and clean["GPU_execution"] is clean["model_execution"] is clean["model_or_performance_acceptance"] is False and clean["original190_failed_unchanged"] is True, "Cleanup-only D226 evidence/scope changed")
    for key in ("cleanup225", "binding224", "original_model_manifest", "original_failed_outer202"):
        checked(clean[key])
    for ref in clean["advice_payloads"]: checked(ref)
    win, linux, resource = values["dynamic214_Windows84"], values["dynamic214_Linux84"], values["dynamic214_resource"]
    require(win["test_count"] == linux["test_count"] == 84 and win["failures"] == win["errors"] == win["skipped"] == 0 and win["source_and_helpers_before_after_exact"] is True and win["GPU_executed"] is False and linux["status"] == "passed_actual_Linux_CPU84_exact_R4_D_custody" and linux["owned_container_exit0_removed"] is True and linux["GPU_execution"] is linux["model_execution"] is False, "214 actual CPU84 scope differs")
    checked(linux["freeze"]); checked(linux["restored_Linux_receipt"])
    require(resource["status"] == "CPU_prepared_actual_GPU_not_executed" and resource["raw_payload_uncompressed_exact_shape_bytes"] == 11468924928 and resource["independent_offline_backing_bytes"] == 6643384320 and resource["GPU_execution"] is resource["full_model_greedy_proof"] is resource["performance_result"] is resource["capacity_result"] is resource["MPU_P2P_proof"] is False, "214 prepared resource/model-proof scope differs")
    checked(resource["exact_plan"])
    validate_independent214(values["dynamic214_independent"], refs, resource)
    return values, refs


def validate_inputs(args):
    require(args.output_dir.is_absolute() and args.output_dir.drive.lower() == "d:" and not args.output_dir.exists(), "Use a fresh D-only supplementary report directory")
    generation = strict_generation_header(R195.read(args.generation195))
    require(identity(args.base97)["sha256"] == R195.BASE_SHA and generation["base"]["sha256"] == R195.BASE_SHA, "Original97-page base changed")
    for key in ("base", "pdf", "addition", "manifest", "reviewer", "diagnostic184"):
        checked(generation[key])
    validate_reviewer_binding(generation["reviewer"], args.reviewer_sha)
    reviewer = R195.load_module(Path(generation["reviewer"]["path"]), "supplement246_frozen_actual244_review")
    builder = validate_request_builder_record(identity(reviewer.DEPENDENCIES["scoped_cleanup_request_tool"]))
    manifest = R195.read(generation["manifest"]["path"])
    require(manifest["kind"] == R195.MANIFEST_KIND and manifest.get("synthetic_CPU_fixture", False) is False and len(manifest["accepted_points"]) == 9, "Only actual complete fresh-nine manifest accepted")
    reviewer.validate_manifest(manifest, open_reviews=True, replay_raw=True)
    points = []
    for row in manifest["accepted_points"]:
        checked(row["strict_review_identity"]); review = row["strict_review"]
        checked(review["review_request_identity"])
        cleanup = review["owned_teardown"]["scoped_cleanup"]
        require(cleanup["status"] == "passed_independent_exact16_FD_single_advice_original60_chain" and cleanup["file_count"] == 16 and cleanup["advice_per_file"] == 1 and cleanup["global_drop_cache_called"] is False and cleanup["unchanged_NUMA_gate_required"] is True, "All nine arms/repeats must have the same independently checked scoped policy")
        points.append(review)
    summary, effects = R195.aggregate(points)
    require(summary == generation["summary"] and effects == generation["paired_effects"], "195 tables are not the independently reopened actual-nine results")
    values, refs = load_evidence()
    refs["frozen245_request_builder"] = builder
    from pypdf import PdfReader
    from pdf_assembly_cpu import page_snapshot
    base, parent = PdfReader(args.base97), PdfReader(generation["pdf"]["path"])
    require(len(base.pages) == 97 and len(parent.pages) == 97 + generation["addition_pages"] and generation["addition_pages"] > 0, "195 parent/base page count differs")
    for index, page in enumerate(base.pages):
        require(page_snapshot(page, index + 1) == page_snapshot(parent.pages[index], index + 1), "195 already changed the original97 pages")
    return generation, values, refs, len(parent.pages)


def render(args):
    generation, values, refs, parent_pages = validate_inputs(args)
    if args.check_only:
        print(json.dumps({"status": "ready_actual195_and_pinned_evidence_no_PDF_rendered", "parent_pages": parent_pages, "new_pages_planned": 2})); return
    # No rendering imports or output mutations occur until all real-nine gates pass.
    from pypdf import PdfReader, PdfWriter
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from pdf_assembly_cpu import page_snapshot
    pdfmetrics.registerFont(TTFont("ControlledChinese", str(args.font)))
    parent = PdfReader(generation["pdf"]["path"])
    actual_face = pdfmetrics.getFont("ControlledChinese").face.name.decode()
    fonts = parent.pages[-1]["/Resources"]["/Font"].get_object()
    parent_faces = {str(font.get_object().get("/BaseFont", "")).split("+")[-1].lstrip("/") for font in fonts.values()}
    require(actual_face in parent_faces, "Supplement font must match the195 embedded font face")
    args.output_dir.mkdir(parents=True)
    width = A4[0] - 88
    styles = {name: ParagraphStyle(name, fontName="ControlledChinese", fontSize=size, leading=leading, spaceAfter=7, wordWrap="CJK", keepWithNext=name in ("title", "heading")) for name, size, leading in (("title", 18, 25), ("heading", 13, 19), ("body", 9, 14), ("cell", 7.5, 11))}
    story = []
    def add(text, style="body"): story.append(Paragraph(escape(str(text)), styles[style]))
    def table(headers, rows, weights):
        data = [[Paragraph(escape(str(v)), styles["cell"]) for v in row] for row in [headers] + rows]
        obj = Table(data, colWidths=[width * w / sum(weights) for w in weights], repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e5edf2")), ("GRID", (0,0), (-1,-1), .3, colors.HexColor("#c9d2d8")), ("VALIGN", (0,0), (-1,-1), "TOP"), ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6)])); story.extend((obj, Spacer(1,9)))
    clean = values["cleanup_only_D226"]; failed = values["failed190_summary004"]; resource = values["dynamic214_resource"]
    last = failed["points"][-1]["owned_resource_and_timeout_diagnostic"]
    add("受控实验：清理归因与证据边界", "title")
    add("本页接续完整九点195受控报告，保留所有旧页和原失败证据。原190第7点完成了14×512 greedy ID/LP和具名cache＋backend≤8 GiB检查，但owned teardown在原60秒期限内未恢复原NUMA minimum；该轮整体仍失败，第8、9点未启动，不能因后续清理成功而追认。")
    table(["原190第7点诊断", "原件事实"], [["模型输出与具名预算", "完整IDs一致，双参考LP≤0.02；具名cache＋backend≤8 GiB"], ["资源门", f"原NUMA可用{last['last_allowed_NUMA_available_bytes']/1e9:.4f} GB；冻结minimum {last['frozen_minimum_bytes']/1e9:.4f} GB，60秒仍未通过"], ["整体状态", "原190失败保留；不汇总其三轮收益，不填缺失点，不迟到验收"]], [1.2,3.7])
    add("独立cleanup-only实验：16个冻结权重文件", "heading")
    table(["观测", "清理前", "清理后"], [["allowed-NUMA保守可用量（GB）", f"{clean['before_NUMA_available']/1e9:.4f}", f"{clean['after_NUMA_available']/1e9:.4f}"], ["16文件page-cache驻留（GB）", f"{clean['before_cache_bytes']/1e9:.4f}", "0"], ["原minimum（GB）", f"{clean['unchanged_minimum']/1e9:.4f}", "保持相同"], ["只读FD advice总耗时（s）", "-", f"{clean['elapsed_seconds']:.3f}"]], [2.3,1.2,1.2])
    add("GB为十进制；这里只证明post-experiment文件cache恢复。绑定历史完整SHA与当前只读FD的dev/inode/size/mtime/ctime，每文件一次POSIX_FADV_DONTNEED并检查前后FD一致；不读权重payload、不重新计算权重SHA、不改文件、不调用全局drop_caches。GPU/模型执行均为false，原190失败保持。")
    add("本轮每个arm/repeat在stop后使用同一策略，并保留原owned/GPU退出、原60秒deadline及后续原NUMA minimum门。模型权重文件cache按相同cold-start策略处理；不能称为清空整个系统或磁盘控制器cache。模型加载与server ready发生在HTTP请求之前，因此不计入本报告HTTP TTFT；请求内prefill、staging和cohort等待仍在原指标中。")
    add("证据：固定summary004（0a5591845dcf71cc）、独立D226（1479450b2a1d305e），完整bytes/SHA与路径见本增补sidecar。")
    story.append(PageBreak())
    add("动态NoPD：214数值诊断准备", "title")
    add("214目前完成Windows与真实Linux各84项CPU/接口验收，冻结source017全5,251文件与helpers保持字节一致；尚未运行新的GPU、模型或动态容量点。首个计划target继承152的resident-summary/separate-attention CPU DDR baseline，fresh客户端R4、I16K/O512、dynamic batch；不是新的fused/prefetch机制收益实验。")
    table(["214路径", "记录或审查内容"], [["在线记录", "保存每个成功实际decode×48层Q、当前prewrite K/V、output、positions/locs、slot/len和Graph epoch；保存完整prefill prewrite KV"], ["减小raw体积", "实际gather的selectedKV及backing bounds按连续BF16 uint16、小端/C order记SHA＋shape/dtype；转换float前取得实际摘要字节"], ["stop之后离线审查", "单份独立prewrite history；stream gzip payload/hashchain，绑定原trajectory/RID/generation/token history，重建SHA与原容差attention输出"], ["必须完整", "全部48×511才可通过；记录terminal只是完整性，不使用GPU flags代替数值证明"]], [1.1,3.8])
    add("摘要观测仍是Quest backing bounds，未直接证明prefetch score双buffer字节。Attention raw只覆盖给定实际投影QKV下的cache/selection/output；完整模型仍须独立baseline原始full512 greedy ID/LP和旧fixed-reference/bitwise门，不覆盖projection、MLP、logits或MPU/P2P。")
    table(["工作量／资源", "准备阶段量化"], [["CPU工作量", "synthetic真实Qwen shape原oracle函数约60-62分钟/R4；不含GPU、D2H、hash/压缩/I/O和模型baseline，214额外审查成本另计"], ["raw与独立历史", f"payload未压缩{resource['raw_payload_uncompressed_exact_shape_bytes']/2**30:.3f} GiB；offline单份history {resource['independent_offline_backing_bytes']/2**30:.3f} GiB，实际模型gzip比率未知"], ["额外空间", "payload16 GiB＋index/trajectory8 GiB＋disk reserve12 GiB；归档/恢复并存时server与D盘各建议60 GiB"], ["CPU内存", "record/offline transient各512 MiB；offline allowed-NUMA余量至少18.687 GiB（含12 GiB reserve）"]], [1.3,3.6])
    add("这些reference/record资源均单列，不侵占原target cache＋backend 8 GiB账本。代码准备、CPU fake Graph和synthetic raw重放不等于实际GPU acquisition；需要新的完整来源、资源、owned-stop和一次具体R4授权后才进入诊断。R4也不能追认R14动态容量或MPU容量甜点区。")
    add("证据：214 Windows84（4671078fbf320cc0）、Linux84（bf5414c6dbe774f9）、resource（534142d6bbbb946f）、独立CPU/R4审查（60200deb30d466e4）。独审复核source/helpers、CPU84、R4资源与synthetic单层raw；实际R4诊断仍待执行，不填未完成收益数据。")
    addition = args.output_dir / "scoped-cleanup-dynamic214-addition246.pdf"
    def footer(canvas, doc):
        canvas.setFont("ControlledChinese", 7); canvas.drawString(44,29,"XM/Qwen 清理与动态数值诊断增补 · source017"); canvas.drawRightString(A4[0]-44,29,str(parent_pages+doc.page))
    SimpleDocTemplate(str(addition), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=43, bottomMargin=51).build(story,onFirstPage=footer,onLaterPages=footer)
    extra = PdfReader(addition); require(len(extra.pages) == 2, "Supplement layout must be exactly two pages; no partial merge")
    writer = PdfWriter(); writer.append(parent); writer.append(extra)
    merged = args.output_dir / "priority-report-xm-qwen-controlled-plus-cleanup-dynamic246.pdf"
    with merged.open("xb") as stream: writer.write(stream)
    final = PdfReader(merged); require(len(final.pages) == parent_pages + 2, "Supplement page count differs")
    snapshots = []
    for index,page in enumerate(parent.pages):
        snapshot = page_snapshot(page,index+1); require(snapshot == page_snapshot(final.pages[index],index+1), "Preserved195 page changed"); snapshots.append(snapshot)
    receipt = {"kind":"source017_scoped_cleanup_dynamic214_report246_pending_visual_QA_v1", "status":"pending_visual_QA", "base":identity(args.base97), "base_pages_preserved":97, "generation195":identity(args.generation195), "parent195":generation["pdf"], "parent195_pages_preserved":parent_pages, "parent195_page_snapshots":snapshots, "addition":identity(addition), "addition_pages":2, "pdf":identity(merged), "font":identity(args.font), "font_face":actual_face, "helper":identity(__file__), "sources":refs, "explicit_frozen244_reviewer":generation["reviewer"], "frozen245_request_builder":refs["frozen245_request_builder"], "dynamic214_independent_CPU_review_checked":True, "ninepoint195_actual_replayed":True, "original190_failure_preserved":True, "cleanup_only_is_model_or_performance_acceptance":False, "dynamic214_GPU_model_executed":False, "dynamic_NoPD_accepted_points":0, "capacity_result":False, "MPU_P2P_proof":False, "new_pages_visually_reviewed":False, "all_page_pixel_preservation_pending_Root_QA":True}
    with (args.output_dir/"report-generation246.json").open("x",encoding="utf-8") as stream: json.dump(receipt,stream,indent=2,ensure_ascii=False,allow_nan=False); stream.write("\n")
    print(json.dumps({"status":receipt["status"],"pdf":identity(merged),"pages":len(final.pages)},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--generation195",type=Path,required=True); parser.add_argument("--base97",type=Path,required=True); parser.add_argument("--reviewer-sha",required=True); parser.add_argument("--output-dir",type=Path,required=True); parser.add_argument("--font",type=Path,default=Path("C:/Windows/Fonts/simhei.ttf")); parser.add_argument("--check-only",action="store_true"); render(parser.parse_args())
