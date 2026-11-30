"""Append an explicit tradeoff verdict from the already reviewed actual nine points."""
import argparse
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape
from pdf_assembly_cpu import page_snapshot
import render_source017_controlled_append195 as R


def identity(path):
    path = Path(path)
    data = path.read_bytes()
    return {'path': str(path.resolve()), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def checked(row):
    actual = identity(row['path'])
    R.require(all(actual[k] == row[k] for k in ('bytes', 'sha256')), 'Changed reviewed input: ' + row['path'])
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generation195', type=Path, required=True)
    parser.add_argument('--generation246', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    R.require(args.output_dir.is_absolute() and args.output_dir.drive.lower() == 'd:' and not args.output_dir.exists(), 'Fresh D-only verdict directory required')
    a, b = R.read(args.generation195), R.read(args.generation246)
    R.require(a['controlled_points'] == 9 and a['original_raw_replayed_by_manifest_validator'] is True and a['base_pages_preserved'] == 97 and a['source_commit'] == R.SOURCE, 'Actual complete nine-point report required')
    R.require(b['ninepoint195_actual_replayed'] is True and b['generation195'] == identity(args.generation195) and b['parent195'] == a['pdf'], '246 does not bind this reviewed195')
    R.require(a['dynamic_NoPD_accepted_points'] == b['dynamic_NoPD_accepted_points'] == 0 and a['capacity_result'] is b['capacity_result'] is a['MPU_P2P_proof'] is b['MPU_P2P_proof'] is False, 'Scope changed')
    for row in [a[k] for k in ('base', 'pdf', 'addition', 'manifest', 'reviewer')] + [b[k] for k in ('pdf', 'addition', 'font')]: checked(row)
    manifest = R.read(a['manifest']['path'])
    summary, effects = R.aggregate([x['strict_review'] for x in manifest['accepted_points']])
    R.require(summary == a['summary'] and effects == a['paired_effects'], 'Verdict statistics differ from accepted cases')
    by_pair = {(x['from_arm'], x['to_arm']): x for x in effects}
    for arm in ('fused', 'combined'):
        effect = by_pair[('baseline', arm)]
        R.require(effect['named_net_saved_MiB'] > 0 and summary[arm]['max_LP_error'] == 0, 'Observed memory/numeric verdict changed')
        for key in ('stable_TBT_reduction_percent', 'complete_throughput_gain_percent', 'decode_CUDA_reduction_percent'):
            R.require(all(x < 0 for x in effect[key]['cases']), 'This verdict requires all three observed repeats to be slower')
    from pypdf import PdfReader, PdfWriter
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    parent = PdfReader(b['pdf']['path'])
    R.require(len(parent.pages) == 97 + a['addition_pages'] + b['addition_pages'], 'Parent page count changed')
    args.output_dir.mkdir(parents=True)
    pdfmetrics.registerFont(TTFont('VerdictChinese', b['font']['path']))
    styles = {name: ParagraphStyle(name, fontName='VerdictChinese', fontSize=size, leading=leading, spaceAfter=7, wordWrap='CJK', keepWithNext=name in ('title', 'heading')) for name, size, leading in (('title',18,25),('heading',12,18),('body',9,14),('cell',7.7,11))}
    story = []
    def add(text, style='body'): story.append(Paragraph(escape(str(text)), styles[style]))
    def metric(value): return f"{value['mean']:.3f} ± {value['sample_std']:.3f}"
    def increase(value): return f"{-value['mean']:.2f} ± {value['sample_std']:.2f}"
    add('受控实验结论：节省显存、性能退化', 'title')
    add('单张H800 PCIe、Qwen＋Quest、全量KV在CPU DDR；同cap79,104、同8 GiB具名cache＋backend预算上限，输入16K／输出512，C14＝B14，屏障开启，三次独立重复并采集完整token／logprob。九点全512 greedy IDs与双参考一致，最大选中token LP误差为0。')
    headers = ['路径','稳定HTTP TBT ms','完整输出 token/s','具名净省 MiB','TBT增加 %','吞吐下降 %']
    rows = []
    for arm in ('baseline','fused','combined'):
        item = summary[arm]; effect = by_pair.get(('baseline',arm))
        rows.append([R.LABELS[arm], metric(item['stable_mean_TBT_ms']), metric(item['complete_output_tokens_per_second']), '-' if effect is None else f"{effect['named_net_saved_MiB']:.3f}", '-' if effect is None else increase(effect['stable_TBT_reduction_percent']), '-' if effect is None else increase(effect['complete_throughput_gain_percent'])])
    cells = [[Paragraph(escape(str(x)), styles['cell']) for x in row] for row in [headers]+rows]
    table = Table(cells, colWidths=[95,91,91,65,80,85], repeatRows=1)
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5edf2')),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#c9d2d8')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([table,Spacer(1,9)])
    add('表值为均值±样本标准差；百分比逐repeat配对后汇总。此处直接写“增加／下降”，对应前表的负“下降%／提升%”。三次重复均观测到速度退化，显存净省不能直接等同于吞吐或请求容量收益。')
    add('两项机制的取舍', 'heading')
    add(f"融合路径相对基线净省{by_pair[('baseline','fused')]['named_net_saved_MiB']:.3f} MiB，主要来自384 MiB FlashInfer workspace被更小的融合计划空间替代。组合路径再净省{by_pair[('fused','combined')]['named_net_saved_MiB']:.3f} MiB；它同时改变摘要驻留位置和预取，不能据此单独归因纯预取。两层HBM暂存等新增空间已计入净值。这是去重具名持久owner账本，未代表整卡allocator／NVML峰值。")
    add(f"511次模型decode forward的CUDA合计为{summary['baseline']['decode_cuda_seconds']['mean']:.3f}→{summary['fused']['decode_cuda_seconds']['mean']:.3f}→{summary['combined']['decode_cuda_seconds']['mean']:.3f} s；相对基线分别增加{increase(by_pair[('baseline','fused')]['decode_CUDA_reduction_percent'])}%和{increase(by_pair[('baseline','combined')]['decode_CUDA_reduction_percent'])}%。它是模型forward窗口，包含数据访问和依赖等待，不能直接当作attention单kernel计时。")
    add('为什么完整mean TBT可以高于P99', 'heading')
    add(f"基线完整mean TBT为{summary['baseline']['mean_TBT_ms']['mean']:.3f} ms，case P99汇总为{summary['baseline']['case_p99_TBT_ms']['mean']:.3f} ms。每请求首个y1→y2边界间隔平均约{summary['baseline']['first_boundary_mean_ms']['mean']/1000:.3f} s；14个边界只占14／7154＝0.196%，能拉高均值却落在P99之外。稳定窗口逐请求仅排除此一个边界，保留14×510个真实HTTP间隔；它仍不等同纯kernel或普通动态NoPD指标。")
    add('本轮能下的结论与下一步', 'heading')
    add('当前证据证明该CPU DDR受控点的显存节省和速度代价，尚未证明更大动态请求容量、持续QPS、MPU/P2P或性价比收益；Quest摘要适配也不是训练型K-index。下一步先在同B14窗口独立拆分SM gather、TMA attention、摘要传输及依赖等待，并做独立开关对照定位退化；随后再验证动态NoPD容量和第二卡MPU通路。')
    extra = args.output_dir/'controlled-verdict253.pdf'
    def footer(canvas,doc):
        canvas.setFont('VerdictChinese',7);canvas.drawString(44,29,'XM/Qwen 受控结论 · source017');canvas.drawRightString(A4[0]-44,29,str(len(parent.pages)+doc.page))
    SimpleDocTemplate(str(extra),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=43,bottomMargin=51).build(story,onFirstPage=footer,onLaterPages=footer)
    addition = PdfReader(extra);R.require(len(addition.pages)==1,'Verdict layout must be one page')
    writer=PdfWriter();writer.append(parent);writer.append(addition)
    final=args.output_dir/'priority-report-xm-qwen-controlled-final253.pdf'
    with final.open('xb') as stream:writer.write(stream)
    merged=PdfReader(final)
    for index,page in enumerate(parent.pages):R.require(page_snapshot(page,index+1)==page_snapshot(merged.pages[index],index+1),'Preserved parent page changed')
    receipt={'kind':'source017_controlled_verdict253_pending_visual_QA','status':'pending_visual_QA','base':a['base'],'base_pages_preserved':97,'generation195':identity(args.generation195),'generation246':identity(args.generation246),'parent246':b['pdf'],'parent246_pages_preserved':len(parent.pages),'pdf':identity(final),'addition':identity(extra),'addition_pages':1,'helper':identity(__file__),'controlled_points':9,'summary':summary,'paired_effects':effects,'paired_formula_used':True,'all_three_repeats_slower':True,'dynamic_NoPD_accepted_points':0,'capacity_result':False,'MPU_P2P_proof':False,'new_pages_visually_reviewed':False}
    (args.output_dir/'report-generation253.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'pdf':str(final),'pages':len(merged.pages),'status':receipt['status']}))


if __name__=='__main__':main()
