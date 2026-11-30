"""Bind the actual visual review and deliver small reviewed result/code artifacts."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

E = Path(__file__).resolve().parent.parent
REPO = Path('D:/skyler/xm-qwen')


def identity(path):
    path = Path(path); data = path.read_bytes()
    return {'path': str(path.resolve()), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def require(ok, text):
    if not ok: raise ValueError(text)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    gpath = E/'output/pdf/controlled-final253-001/report-generation253.json'
    g = read(gpath)
    a = read(g['generation195']['path'])
    qpath = E/'tmp/pdfs/controlled253-QA213-001/raster-qa213.json'
    q = read(qpath)
    require(g['pdf']['sha256'] == 'fcf93a81ec98318937a4c476443a67edca6a5e3bd1d6d2d9541ef0d45621c106' and identity(g['pdf']['path']) == g['pdf'], 'Reviewed final PDF changed')
    require(q['generation'] == identity(gpath) and q['pdf'] == g['pdf'] and q['original97_decoded_and_pixel_identity'] is True and q['all_merged_pages_rendered'] == 104, 'Actual raster review differs')
    require(len(q['addition_pages']) == 7 and [int(Path(x['path']).stem.split('-')[-1]) for x in q['addition_pages']] == list(range(98,105)), 'Seven actually opened pages required')
    for row in q['addition_pages']: require(identity(row['path']) == row, 'Actually inspected PNG changed')
    qa = {'kind':'source017_final_report254_actual_visual_QA','status':'passed','pdf':g['pdf'],'generation253':identity(gpath),'raster_QA213':identity(qpath),'all104_pages_rendered':True,'original97_decoded_and_pixel_exact':True,'new_pages_actually_opened_and_visually_inspected':list(range(98,105)),'page_images':q['addition_pages'],'remaining_layout_defects':[],'missing_glyphs_observed':False,'clipping_or_overlap_observed':False,'footer_page_numbers_correct':True,'reviewer':'/root','independent_interpretation_reviewer':'/root/xm_cohort_protocol','paired_formula_and_scope_review_passed':True}
    qout = E/'output/pdf/controlled-final253-001/visual-qa254.json'
    require(not qout.exists(), 'Visual review already recorded')
    write(qout,qa)
    staging = E/'helpers/staging/scoped_cleanup_v6_001/capsule'
    capsule = REPO/'benchmark/xm_sparse/source017_controls/scoped_cleanup_v6'
    results = REPO/'benchmark/xm_sparse/results/source017_controlled_samecap_r14'
    require(not capsule.exists() and not results.exists(), 'Fresh result/capsule paths required')
    scope = read(staging/'CAPSULE-SCOPE.json')
    for row in scope['files']:
        actual = identity(staging/row['relative_path'])
        require(all(actual[k] == row[k] for k in ('bytes','sha256')), 'Frozen staged payload changed')
    shutil.copytree(staging,capsule)
    for name,role in [('append_controlled_verdict253.py','actual_explicit_tradeoff_report253'),('deliver_controlled_report254.py','actual_visual_QA_and_small_artifact_delivery254')]:
        source=E/'helpers'/name;target=capsule/'helpers'/name
        require(not target.exists(),'Root helper already exists')
        shutil.copyfile(source,target);record=identity(target)
        scope['files'].append({'relative_path':'helpers/'+name,'original_evidence_relative_path':'helpers/'+name,'bytes':record['bytes'],'sha256':record['sha256'],'roles':[role]})
    scope['root_report_additions']=2
    scope['actual_final_report_pages']=104
    scope['PDF_visual_QA_passed']=True
    write(capsule/'CAPSULE-SCOPE.json',scope)
    results.mkdir(parents=True)
    def public_identity(row): return {'filename':Path(row['path']).name,'bytes':row['bytes'],'sha256':row['sha256']}
    summary = {arm:{key:value for key,value in row.items() if key!='cases'} for arm,row in a['summary'].items()}
    publication={'kind':'source017_controlled_samecap_R14_reviewed_result_v1','status':'accepted_9_actual_GPU_points_and_independent_raw_review','runtime_source_commit':a['source_commit'],'model':'Qwen3-30B-A3B-Thinking-2507','adaptation':'Quest min/max summary offload/prefetch; not trained K-index','hardware':'single H800 PCIe; full KV in CPU DDR','input_tokens_per_request':16384,'output_tokens_per_request':512,'client_concurrency':14,'actual_and_captured_decode_batch':14,'decode_forwards_per_case':511,'cohort_barrier_enabled':True,'physical_KV_slots_per_arm':79104,'named_cache_plus_backend_ceiling_bytes':8*2**30,'independent_repeats_per_arm':3,'point_count':9,'all_greedy_IDs_exact_against_both_references':True,'max_selected_token_logprob_error':0.0,'summary':summary,'paired_effects':a['paired_effects'],'formula':'Compute percentage per matched repeat, then mean and sample standard deviation; no ratio-of-means substitution.','memory_scope':'Deduplicated registered persistent cache/backend owners, not whole-card allocator or NVML peak.','timing_scope':'Full evidence-collected HTTP requests; stable HTTP removes only first singleton boundary; CUDA is sum of model forwards, not single attention kernel.','original190_failed_preserved':True,'dynamic_NoPD_accepted_points':0,'capacity_result':False,'MPU_P2P_proof':False,'cost_or_SLO_result':False,'sources':{'manifest':public_identity(a['manifest']),'reviewer':public_identity(a['reviewer']),'independent_receipt250':public_identity(identity(E/'review250-003/receipt250.json')),'generation195':public_identity(identity(g['generation195']['path'])),'final_PDF_on_D':public_identity(g['pdf']),'visual_QA':public_identity(identity(qout))},'PDF_pages':{'preserved_base':97,'total':104,'new':[98,99,100,101,102,103,104]}}
    write(results/'summary.json',publication)
    fields=['arm','metric','mean','sample_std','repeat0','repeat1','repeat2']
    with (results/'metrics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(fields)
        for arm,row in summary.items():
            for key,value in row.items():
                if isinstance(value,dict) and set(('mean','sample_std','cases')).issubset(value):writer.writerow([arm,key,value['mean'],value['sample_std'],*value['cases']])
    with (results/'paired-effects.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['from_arm','to_arm','metric','mean','sample_std','repeat0','repeat1','repeat2'])
        for row in a['paired_effects']:
            for key,value in row.items():
                if isinstance(value,dict):writer.writerow([row['from_arm'],row['to_arm'],key,value['mean'],value['sample_std'],*value['cases']])
    shutil.copyfile(a['chart']['path'],results/'controlled-three-repeat.png')
    (results/'.gitattributes').write_text('* -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n',encoding='utf-8')
    (results/'README.md').write_text('''# Reviewed same-cap B14 result

Nine actual GPU cases passed independent raw review, including both full512
greedy references, actual/captured B14, staging, budget and original teardown
gates. `summary.json` preserves all per-metric repeated measurements and
paired formulas; CSV files expose the same values and the PNG shows the
three-repeat comparison. This is a controlled same-cap software comparison.

At this single-H800 CPU-DDR point, fused and combined save 380.008 and
713.328 MiB of named persistent owners but increase stable HTTP TBT by
31.85% and 41.04%; full-request throughput falls 15.99% and 19.90%.
CUDA-forward time also increases. These are measured costs at this point,
not dynamic request capacity, whole-card peak, MPU/P2P or a pure-prefetch
conclusion. Next, profile the same B14 path and isolate retrieval, attention,
summary transfer and dependency waits with independent switches.

The full104-page PDF and raw evidence stay on D:. Pages98-104 append to the
original97, whose content and raster pixels are unchanged. Source identities
are included here; full raw/reference/visual receipts are external assets.
The new249 archive and the older043 reference originals are both needed for
independent reproduction. See the scoped_cleanup_v6 capsule's evidence scope.
''',encoding='utf-8')
    section='''

## Source017: accepted same-cap B14 three-repeat comparison

The fresh scoped239/227 campaign completed nine real GPU points and passed
independent244/245 review plus full raw replays. All fourteen512-token greedy
sequences match both original067 and same-cap173 references, max selected
token logprob error0. All511 forwards have actual/capturedB14 and complete
staging joins. Each arm uses cap79,104 and the same8GiB named-owner ceiling.
The old190 seventh-point teardown failure remains unchanged.

| Path | Stable HTTP TBT ms (mean±sample std) | Complete output token/s | Named net saving MiB | Paired TBT increase % | Paired throughput decrease % |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 40.605±0.061 | 205.456±0.343 | 0 | - | - |
| fused | 53.538±0.586 | 172.609±1.267 | 380.008 | 31.850±1.377 | 15.988±0.535 |
| combined | 57.271±0.062 | 164.580±0.687 | 713.328 | 41.045±0.134 | 19.895±0.289 |

This controlled CPU-DDR adaptation saves named persistent memory while
slowing decode and full requests. CUDA-forward sums increase from18.668s
to25.096s/27.244s; these windows are not single attention-kernel timings.
Paired percentages are computed within repeat before aggregation. The
stable HTTP window excludes only the first boundary interval per request.
Full mean TBT may exceed P99 because14 long first boundaries are only0.196%
of7154 intervals. All original full-request metrics remain available.

The fused backend replaces384MiB FlashInfer workspace with3.664MiB while
adding0.328MiB registered cache/plan space. Combined moves347.813MiB summary
storage to CPU with14.492MiB HBM staging, net333.320MiB beyond fused. These
are persistent named owners, not total allocator/reserved/NVML peaks.
Combined changes both summary residency and prefetch; its difference from
fused is not a pure-prefetch effect. No dynamic NoPD capacity, sustainedQPS,
MPU/P2P or economic optimum is accepted. Profile this sameB14 path before
attributing the slowdown to a particular kernel or transfer mechanism.

Reviewed JSON/CSV/figure: [same-cap result](results/source017_controlled_samecap_r14/README.md).
Frozen code and external-evidence prerequisites:
[scoped cleanup/review capsule](source017_controls/scoped_cleanup_v6/README.md).
The104-page PDF stays onD; original97 pages are pixel-identical. New249 and
old043 raw-reference closures are separate, explicitly checked assets.
'''
    path=REPO/'benchmark/xm_sparse/RESULTS.md';old=path.read_text(encoding='utf-8')
    require('## Source017: accepted same-cap B14 three-repeat comparison' not in old,'Results already delivered')
    path.write_text(old+section,encoding='utf-8')
    paths=[p for root in (capsule,results) for p in sorted(root.rglob('*')) if p.is_file()]
    receipt={'status':'passed_visual_QA_and_small_artifact_delivery','visual_QA':identity(qout),'PDF':g['pdf'],'capsule_files':len([x for x in paths if capsule in x.parents]),'result_files':len([x for x in paths if results in x.parents]),'files':[{'path':x.relative_to(REPO).as_posix(),'bytes':identity(x)['bytes'],'sha256':identity(x)['sha256']} for x in paths],'RESULTS':identity(path),'GPU_execution':False,'original_raw_or_source_modified':False}
    write(E/'controlled-report-Git-delivery254.json',receipt)
    print(json.dumps({'status':receipt['status'],'capsule_files':receipt['capsule_files'],'result_files':receipt['result_files'],'PDF_pages':104}))


if __name__=='__main__':main()
