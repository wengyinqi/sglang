"""Append measured controlled same-cap results while preserving current022."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

BASE_SHA = "e10c5a6a7f105f6bff4973e7ddc5c367e31b8b01f7c38f581dfe7222e39408a4"
DIAG_SHA = "511f66b07ccd15be95a217d7fa9b46e17a893d6de7cc0e7ae87d51c23540f1e9"
SOURCE = "3ca21f0089b30e13b254491f2b086f073ad11f10"
MANIFEST_KIND = "source017_controlled_cohort_samecap_physical_cap_pressure_append_manifest_v3"
LABELS = {"baseline": "HiSparse 基线", "fused": "融合 TMA", "combined": "融合＋摘要卸载/预取"}
METRICS = ("mean_TBT_ms", "case_p99_TBT_ms", "mean_TTFT_ms", "request_TPOT_ms", "complete_output_tokens_per_second")
MIB = 1 << 20


def require(value, message):
    if not value:
        raise ValueError(message)


def identity(path):
    data = Path(path).read_bytes()
    return {"path": str(Path(path).resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def read(path):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + x)))


def checked(record):
    actual = identity(record["path"])
    require(all(actual[k] == record[k] for k in ("bytes", "sha256")), "Changed input: " + record["path"])


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aggregate(points):
    require(len(points) == 9, "Exactly three arms by three independent repeats are required")
    grouped = {arm: [] for arm in LABELS}
    seen = set()
    for item in points:
        p = item["point"]
        key = (p["arm"], p["repeat"])
        require(key not in seen and key[0] in LABELS and key[1] in (0, 1, 2), "Wrong/duplicate arm repeat")
        seen.add(key)
        require(p["request_slots_R"] == 14 and p["physical_KV_slots"] == 79104, "Only same-cap R14 accepted")
        t = item["trajectory"]
        require(t["actual_batch_histogram"] == {"14": 511} or t["actual_batch_histogram"] == {14: 511}, "Dynamic batch cannot enter controlled report")
        require(item["numeric_reference"]["max_abs_logprob_error"] <= .02, "Numerical gate failed")
        ledger = item["budget_ledger"]
        total = ledger["measured_total_bytes"]
        headroom = ledger["observed_headroom_bytes"]
        require(total + headroom == (8 << 30) and headroom >= 0, "Named-owner budget does not close")
        grouped[p["arm"]].append(item)
    summary = {}
    for arm, items in grouped.items():
        items.sort(key=lambda x: x["point"]["repeat"])
        require([x["point"]["repeat"] for x in items] == [0, 1, 2], "Missing repeat")
        result = {"arm": arm, "cases": [], "max_LP_error": max(x["numeric_reference"]["max_abs_logprob_error"] for x in items)}
        for metric in METRICS:
            values = [x["complete_HTTP"][metric] for x in items]
            require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values), "Invalid measured metric")
            result[metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values), "cases": values}
        for metric in ("prefill_cuda_seconds", "decode_cuda_seconds"):
            values = [x["trajectory"][metric] for x in items]
            require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values), "Invalid CUDA duration")
            result[metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values), "cases": values}
        for out, field in (("stable_mean_TBT_ms", "mean_TBT_ms"), ("stable_case_p99_TBT_ms", "case_p99_TBT_ms"),
                           ("first_boundary_mean_ms", "first_boundary_mean_ms")):
            stable = [x["complete_HTTP"]["stable_decode_HTTP"] for x in items]
            require(all(x["strict_singleton_intervals"] == 14 * 510 for x in stable), "Incomplete stable HTTP window")
            values = [x[field] for x in stable]
            require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values), "Invalid stable HTTP metric")
            result[out] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values), "cases": values}
        result["max_named_total_bytes"] = max(x["budget_ledger"]["measured_total_bytes"] for x in items)
        selected = max(items, key=lambda x: x["budget_ledger"]["measured_total_bytes"])["budget_ledger"]
        result["selected_cache_bytes"] = selected["measured_cache_bytes"]
        result["selected_backend_bytes"] = selected["measured_unique_backend_bytes"]
        require(result["selected_cache_bytes"] + result["selected_backend_bytes"] == result["max_named_total_bytes"],
                "Cache/backend components must come from the same maximum-total observation")
        result["min_named_headroom_bytes"] = min(x["budget_ledger"]["observed_headroom_bytes"] for x in items)
        result["cases"] = [{"repeat": x["point"]["repeat"], "complete_HTTP": x["complete_HTTP"],
                            "trajectory": x["trajectory"], "budget_ledger": x["budget_ledger"],
                            "numeric_reference": x["numeric_reference"]} for x in items]
        summary[arm] = result
    effects = []
    for left, right in (("baseline", "fused"), ("fused", "combined"), ("baseline", "combined")):
        row = {"from_arm": left, "to_arm": right}
        for out, field, lower in (("mean_TBT_reduction_percent", "mean_TBT_ms", True),
                                  ("stable_TBT_reduction_percent", "stable_mean_TBT_ms", True),
                                  ("complete_throughput_gain_percent", "complete_output_tokens_per_second", False),
                                  ("decode_CUDA_reduction_percent", "decode_cuda_seconds", True)):
            values = [100 * (1 - b / a if lower else b / a - 1)
                      for a, b in zip(summary[left][field]["cases"], summary[right][field]["cases"])]
            row[out] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values), "cases": values}
        row["named_net_saved_MiB"] = (summary[left]["max_named_total_bytes"] - summary[right]["max_named_total_bytes"]) / MIB
        effects.append(row)
    return summary, effects


def render(args):
    require(args.output_dir.is_absolute() and args.output_dir.drive.lower() == "d:", "Report stays on D")
    require(not args.output_dir.exists(), "Use a new report directory")
    require(identity(args.base)["sha256"] == BASE_SHA, "Original97-page current022 changed")
    require(identity(args.diagnostic)["sha256"] == DIAG_SHA, "Actual173 independent184 changed")
    diag = read(args.diagnostic)
    require(diag["status"] == "passed_single_baseline_samecap_fixed_cohort_full512_diagnostic"
            and diag["all14x512_greedy_IDs_exact"] is True
            and diag["selected_token_LP_max_absolute_error"] == 0
            and diag["accepted_NoPD_pressure_points"] == 0, "Wrong diagnostic scope")
    require(len(args.reviewer_sha) == 64 and identity(args.reviewer)["sha256"] == args.reviewer_sha, "Final reviewer must be explicitly frozen")
    reviewer = load_module(args.reviewer, "controlled195_frozen_review")
    manifest = read(args.manifest)
    require(manifest["kind"] == MANIFEST_KIND and manifest.get("synthetic_CPU_fixture", False) is False, "Only actual controlled manifest")
    reviewer.validate_manifest(manifest, open_reviews=True, replay_raw=True)
    points = []
    for row in manifest["accepted_points"]:
        checked(row["strict_review_identity"])
        review = row["strict_review"]
        request = review["review_request_identity"]
        checked(request)
        # The manifest validator already replays all original requests and
        # compares their typed result to every stored strict review.
        require(review["source"]["marker"]["source_commit"] == SOURCE, "Wrong model runtime revision")
        points.append(review)
    summary, effects = aggregate(points)
    args.output_dir.mkdir(parents=True)
    os.environ["MPLCONFIGDIR"] = str(args.output_dir / "mpl-config")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pypdf import PdfReader, PdfWriter
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from pdf_assembly_cpu import page_snapshot
    pdfmetrics.registerFont(TTFont("ControlledChinese", str(args.font)))
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.7))
    palette = ["#2b5871", "#e08d3c", "#258b80"]
    for ax, field, title in zip(axes.flat,
                               ("stable_mean_TBT_ms", "complete_output_tokens_per_second", "decode_cuda_seconds", "max_named_total_bytes"),
                               ("Stable HTTP decode-window TBT (ms)", "Complete output throughput (token/s)", "511 decode CUDA forwards (s)", "Named cache + backend (MiB)")):
        values = [summary[arm][field] / MIB if field == "max_named_total_bytes" else summary[arm][field]["mean"] for arm in LABELS]
        errors = None if field == "max_named_total_bytes" else [summary[arm][field]["sample_std"] for arm in LABELS]
        ax.bar(range(3), values, yerr=errors, color=palette, capsize=4)
        ax.set_xticks(range(3), ["baseline", "fused", "combined"])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("H800 / Qwen + Quest: controlled B14, cap79104, I16K/O512, n=3", fontsize=11)
    fig.tight_layout()
    chart = args.output_dir / "controlled-samecap-three-repeat.png"
    fig.savefig(chart, dpi=220)
    plt.close(fig)
    width = A4[0] - 88
    styles = {name: ParagraphStyle(name, fontName="ControlledChinese", fontSize=size, leading=leading,
                                  spaceAfter=7, wordWrap="CJK", keepWithNext=name in ("title", "heading"))
              for name, size, leading in (("title", 18, 25), ("heading", 13, 19), ("body", 9, 14), ("cell", 7.5, 11))}
    story = []
    def add(text, style="body"):
        story.append(Paragraph(escape(str(text)), styles[style]))
    def table(headers, rows, weights=None):
        weights = weights or [1] * len(headers)
        data = [[Paragraph(escape(str(value)), styles["cell"]) for value in row] for row in [headers] + rows]
        obj = Table(data, colWidths=[width * x / sum(weights) for x in weights], repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5edf2")),
                                ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#c9d2d8")),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story.extend((obj, Spacer(1, 9)))
    def metric(row, field, digits=2):
        item = row[field]
        return f"{item['mean']:.{digits}f} ± {item['sample_std']:.{digits}f}"
    add("XM/Qwen：同 batch 机制对照增补", "title")
    add("本节追加实际实验结果，保留前97页。单张 H800，Qwen3-30B-A3B-Thinking-2507，全量 KV 在 CPU DDR。两项软件机制为融合 retrieval＋attention 的 TMA 路径，以及 Quest 页面 min/max 摘要卸载/预取适配；不是 DeepSeek/GLM 的训练型 K-index，也没有 MPU/P2P 硬件实测。")
    add("三臂各三次独立运行，统一物理 KV cap=79,104、registered cache＋backend≤8 GiB、客户端并发 C=14、实际 decode batch B=14、输入16,384 token、输出512 token、seed1729。使用同一冻结真实文档 token IDs；这不是 LongBench-v2 官方准确率评测。cohort屏障开启，仅用于同轨迹受控比较。")
    add("为什么先做受控比较", "heading")
    add("原动态 NoPD baseline126与固定B14参考发生输出差异：11/14请求greedy IDs不同，另一个请求LP差0.02124超限。该失败原样保留。新same-cap baseline173中，14×512 IDs逐token相同、最大LP差0；全部原staging ready返回先于decode，511步实际及Graph B14。它排除了这一固定cohort下的cap疑问，不能认定batch是原失败的唯一原因。")
    add("本轮九点逐点绑定原参考和same-cap173参考，保留greedy ID exact、LP≤0.02、原staging返回及RID/ordinal/Graph joins。动态NoPD正确性和容量扫描仍单列待验证；下表不能替代这些证据。")
    table(["实验变量", "本轮控制"], [["请求集合、输出轨迹、batch", "每臂同16K/O512请求；511次B14 decode"],
          ["物理KV与预算", "统一79,104槽位；按实际去重owner观察检查8 GiB"],
          ["变化项", "baseline → fused → combined；三轮均衡运行顺序"],
          ["统计口径", "三次case均值±样本标准差；不是置信区间"],
          ["未完成", "动态NoPD、最大请求容量、持续QPS、MPU/P2P、小时成本/SLO"]], [1.2, 3.6])
    add("本轮native轨迹逐步核对RID到输入行的顺序，并从已重开的完整greedy输出推导上一步token历史；没有逐步捕获模型实际input tensor。动态NoPD的独立录制/teacher-forced验证另行建设，不能用这里的推导历史冒充实际张量录制。")
    story.append(PageBreak())
    add("Table 3 风格：完整请求与 decode 成本", "heading")
    table(["路径", "mean TBT ms", "case P99 TBT ms", "输出token/s", "LP最大差"],
          [[LABELS[a], metric(x, "mean_TBT_ms"), metric(x, "case_p99_TBT_ms"),
            metric(x, "complete_output_tokens_per_second"), f"{x['max_LP_error']:.6g}"] for a, x in summary.items()], [1.7, 1, 1.15, 1.2, .7])
    table(["路径", "mean TTFT ms", "HTTP-close TPOT ms", "prefill CUDA s", "decode CUDA s"],
          [[LABELS[a], metric(x, "mean_TTFT_ms"), metric(x, "request_TPOT_ms"),
            metric(x, "prefill_cuda_seconds", 3), metric(x, "decode_cuda_seconds", 3)] for a, x in summary.items()], [1.6, 1.1, 1.2, 1.1, 1.1])
    add("TBT由每请求511个相邻singleton SSE间隔计算，P99先在每case的14×511个间隔上计算后再汇总三case。HTTP-close TPOT保留请求关闭尾部；mean TBT与它不能直接互换。完整吞吐包含prefill、staging、屏障等待、主机和HTTP开销；三臂均开启完整token/logprob与累计SSE采集，存在共同的采集开销，不与text-only结果直接拼接。decode CUDA列仅为本轮511个模型forward测得时间的合计，不是单个attention kernel耗时。")
    table(["路径", "稳定窗口mean TBT ms", "稳定窗口P99 TBT ms", "首个边界间隔mean ms"],
          [[LABELS[a], metric(x, "stable_mean_TBT_ms"), metric(x, "stable_case_p99_TBT_ms"),
            metric(x, "first_boundary_mean_ms")] for a, x in summary.items()], [1.7, 1.25, 1.25, 1.25])
    add("稳定窗口逐请求排除y1→y2这一个prefill/cohort到decode的边界间隔，仅保留y2→y3至y511→y512，共14×510个真实HTTP间隔。它用于减少首个边界等待的影响，不是纯kernel计时，也不证明动态NoPD到达过程。全部511间隔的原始指标和门槛仍保留。")
    table(["配对比较", "稳定TBT下降 %", "完整吞吐提升 %", "decode CUDA下降 %"],
          [[LABELS[x["from_arm"]] + " → " + LABELS[x["to_arm"]], metric(x, "stable_TBT_reduction_percent"),
            metric(x, "complete_throughput_gain_percent"), metric(x, "decode_CUDA_reduction_percent")] for x in effects], [2, 1.1, 1.2, 1.2])
    add("百分比先逐repeat配对求值，再汇总三次均值±样本标准差；负值代表变慢。这回答同cap/同B/同请求条件下的机制成本。combined同时改变摘要驻留位置和预取，不能把fused→combined差额全部称为纯预取收益。纯预取对照沿用原报告中的独立开关实验。")
    story.append(PageBreak())
    add("Appendix A.2 风格：显存与执行范围", "heading")
    story.append(Image(str(chart), width=width, height=width * 5.7 / 8.8))
    table(["路径", "cache MiB", "backend MiB", "total最大 MiB", "headroom最小 MiB", "净省 MiB"],
          [[LABELS[a], f"{x['selected_cache_bytes']/MIB:.3f}", f"{x['selected_backend_bytes']/MIB:.3f}",
            f"{x['max_named_total_bytes']/MIB:.3f}", f"{x['min_named_headroom_bytes']/MIB:.3f}",
            f"{(summary['baseline']['max_named_total_bytes']-x['max_named_total_bytes'])/MIB:.3f}"] for a, x in summary.items()], [1.65, 1, 1, 1.1, 1.25, 1])
    add("这里核算去重registered cache＋backend；headroom与total在同一观察中闭合。它不包括整卡weights、未暴露临时workspace、Graph私有池或NVML峰值，不能称为整卡HBM peak。融合替换FlashInfer的384 MiB workspace是主要节省来源之一，该workspace不是存放历史KV或Quest持久摘要的空间。")
    add(f"同一最大total观察下，baseline→fused的cache变化为{(summary['fused']['selected_cache_bytes']-summary['baseline']['selected_cache_bytes'])/MIB:+.3f} MiB，backend变化为{(summary['fused']['selected_backend_bytes']-summary['baseline']['selected_backend_bytes'])/MIB:+.3f} MiB；fused→combined的cache变化为{(summary['combined']['selected_cache_bytes']-summary['fused']['selected_cache_bytes'])/MIB:+.3f} MiB。这里显示净效果及组成，不把新增融合计划空间忽略掉。")
    add("三臂实际decode均为每case511次B14，Graph捕获与运行B一致，14请求完整prefill并且原staging ready返回先于decode。此处没有动态batch带来的吞吐归因混杂，但仍是有屏障的受控框架测量，不能外推普通NoPD到达过程。")
    story.append(PageBreak())
    add("本轮结论与后续验证", "heading")
    for x in effects:
        add(f"{LABELS[x['from_arm']]} → {LABELS[x['to_arm']]}：配对稳定窗口TBT下降{metric(x, 'stable_TBT_reduction_percent')}%，全部间隔mean TBT下降{metric(x, 'mean_TBT_reduction_percent')}%，完整吞吐提升{metric(x, 'complete_throughput_gain_percent')}%，decode CUDA时间下降{metric(x, 'decode_CUDA_reduction_percent')}%。注册owner净省{x['named_net_saved_MiB']:.3f} MiB。三次重复的波动如表所示；这些数值仅适用于当前受控点。")
    add("显存净省提供容量扫描依据，并未证明可承载请求数增加。此前三个不同cap的初始化观察仅证明baseline79104、fused83136、combined86720能在对应具名预算下分配；没有完整动态请求容量证据。动态NoPD需在真实mixed-B/history上建立独立对应数值证明，再进行R15/R16/R17实际准入和容量扫描。")
    add("摘要卸载/预取适配具有模型范围限制。真正训练型K-index的K向量、scale、映射/LRU和workspace应在DeepSeek或GLM各自基线上独立核算。SLO及小时成本尚未确定，不给性价比甜点区结论。单H800也不能证明GPU模拟MPU的跨卡load/store、miss resolve、输出一致性和fabric收益。")
    add("冻结模型runtime：source017 / " + SOURCE + "。Git研究分支可收录新工具和报告，不能替代运行源码身份。所有本节表值经冻结reviewer重开原始证据；没有用CPU fixture填补缺失点。逐case数值、来源文件SHA及检查口径保存在报告sidecar。")
    addition = args.output_dir / "xm-qwen-controlled-addition.pdf"
    def footer(canvas, doc):
        canvas.setFont("ControlledChinese", 7)
        canvas.drawString(44, 29, "XM/Qwen 同cap受控实验增补 · source017")
        canvas.drawRightString(A4[0] - 44, 29, str(97 + doc.page))
    SimpleDocTemplate(str(addition), pagesize=A4, leftMargin=44, rightMargin=44,
                      topMargin=43, bottomMargin=51).build(story, onFirstPage=footer, onLaterPages=footer)
    before, after = PdfReader(args.base), PdfReader(addition)
    require(len(before.pages) == 97, "Expected original97pages")
    writer = PdfWriter()
    writer.append(before)
    writer.append(after)
    merged = args.output_dir / "priority-report-xm-qwen-controlled.pdf"
    with merged.open("xb") as stream:
        writer.write(stream)
    final = PdfReader(merged)
    for i, page in enumerate(before.pages):
        require(page_snapshot(page, i + 1) == page_snapshot(final.pages[i], i + 1), "Original page changed")
    receipt = {"kind": "source017_controlled_samecap_report_generated_pending_visual_QA_v1", "status": "pending_visual_QA",
               "source_commit": SOURCE, "base": identity(args.base), "base_pages_preserved": 97,
               "addition": identity(addition), "addition_pages": len(after.pages), "pdf": identity(merged),
               "manifest": identity(args.manifest), "reviewer": identity(args.reviewer), "diagnostic184": identity(args.diagnostic),
               "original_raw_replayed_by_manifest_validator": True,
               "controlled_points": 9, "dynamic_NoPD_accepted_points": 0, "capacity_result": False, "MPU_P2P_proof": False,
               "summary": summary, "paired_effects": effects, "chart": identity(chart),
               "source_preservation_scope": "Decoded page content, text, boxes and rotation exact; all-page raster/visual QA pending"}
    (args.output_dir / "report-generation.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"pdf": str(merged), "status": receipt["status"], "pages": len(final.pages)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reviewer", type=Path, required=True)
    parser.add_argument("--reviewer-sha", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/simhei.ttf"))
    render(parser.parse_args())
