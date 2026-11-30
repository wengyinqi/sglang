"""Diagnostic-only CPU observation of original staging return and forward metadata.

No CUDA query, tensor access, synchronization or queue modification is added.
Original methods execute once and their return objects and exceptions are retained.
"""
from contextlib import contextmanager
import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time

MAX_EVENTS = 200000
EVENTS = []
INVALID = False
ERRORS = []


def require(ok, message):
    if not ok:
        raise ValueError(message)


def record_invalid(error):
    global INVALID
    INVALID = True
    try:
        if len(ERRORS) < 64:
            ERRORS.append({'error_type': type(error).__name__})
    except BaseException:
        pass


def observe(factory):
    """Observation failure poisons evidence while preserving original semantics."""
    try:
        require(len(EVENTS) < MAX_EVENTS, 'Diagnostic staging event buffer exceeded')
        EVENTS.append({'monotonic_ns': time.monotonic_ns(), **factory()})
    except BaseException as error:
        record_invalid(error)


def req_metadata(req):
    return {'request_id': req.rid, 'req_pool_idx': req.req_pool_idx, 'hisparse_staging': req.hisparse_staging}


def patch_coordinator(cls):
    require(not getattr(cls, '_xm_staging_observer157_installed', False), 'Duplicate staging coordinator observer')
    original_admit, original_collect = cls.admit_request_into_staging, cls.collect_ready_reqs

    @functools.wraps(original_admit)
    def admit(self, req, *args, **kwargs):
        try:
            result = original_admit(self, req, *args, **kwargs)
        except BaseException as error:
            observe(lambda: {'type': 'original_admit_exception', 'request_id': req.rid, 'exception_type': type(error).__name__})
            raise
        observe(lambda: {'type': 'original_admit_return', **req_metadata(req), 'prefill_fill_len': len(req.fill_ids)})
        return result

    @functools.wraps(original_collect)
    def collect(self, *args, **kwargs):
        try:
            result = original_collect(self, *args, **kwargs)
        except BaseException as error:
            observe(lambda: {'type': 'original_collect_exception', 'exception_type': type(error).__name__})
            raise
        try:
            has_results = bool(result)
        except BaseException as error:
            record_invalid(error)
            return result
        if has_results:
            observe(lambda: {'type': 'original_collect_ready_return', 'ready_requests': [req_metadata(req) for req in result]})
        return result

    cls.admit_request_into_staging, cls.collect_ready_reqs = admit, collect
    cls._xm_staging_observer157_installed = True


def patch_timer(cls, identity):
    require(not getattr(cls, '_xm_staging_observer157_installed', False), 'Duplicate staging forward observer')
    original_wrap, original_flush = cls.wrap, cls.flush_idle

    @contextmanager
    @functools.wraps(original_wrap)
    def wrap(timer, batch):
        observe(lambda: {'type': 'staging_forward_start', 'sequence': timer._sequence, 'forward_mode': batch.forward_mode.name.lower(), 'request_ids': [req.rid for req in batch.reqs], 'request_state': [req_metadata(req) for req in batch.reqs]})
        with original_wrap(timer, batch):
            yield

    @functools.wraps(original_flush)
    def flush_idle(timer):
        result = original_flush(timer)
        if not EVENTS and not INVALID:
            return result
        try:
            path = Path(timer.path).with_name('staging157-' + Path(timer.path).stem + '.ndjson')
            initialized = getattr(timer, '_xm_staging_observer157_initialized', False)
            with path.open('a' if initialized else 'x', encoding='utf-8') as output:
                if not initialized:
                    output.write(json.dumps({'type': 'staging_observer_session', 'schema_version': 1, 'observer': identity, 'pid': os.getpid(), 'native_trace_basename': Path(timer.path).name}) + '\n')
                for row in EVENTS:
                    output.write(json.dumps(row) + '\n')
                if INVALID:
                    output.write(json.dumps({'type': 'staging_observer_invalid', 'errors': ERRORS}) + '\n')
                output.write(json.dumps({'type': 'staging_observer_idle_flush', 'last_sequence': timer._sequence - 1}) + '\n')
                output.flush()
                os.fsync(output.fileno())
            EVENTS.clear()
            timer._xm_staging_observer157_initialized = True
        except BaseException as error:
            record_invalid(error)
        return result

    cls.wrap, cls.flush_idle = wrap, flush_idle
    cls._xm_staging_observer157_installed = True


def install_import_hook(identity_path):
    identity = json.loads(Path(identity_path).read_text(encoding='utf-8'))
    require(identity.get('kind') == 'source017_diagnostic_actual_staging_return_observer157_v1' and identity.get('source_commit') == '3ca21f0089b30e13b254491f2b086f073ad11f10', 'Unreviewed staging observer identity')
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == identity.get('observer_sha256'), 'Staging observer changed')
    source_root = Path(identity['source_root']).resolve()
    require(json.loads((source_root / '.mpu-source.json').read_text(encoding='utf-8')) == identity['source_marker'], 'Frozen source marker changed')
    targets = identity['module_sha256']
    require(set(targets) == {'sglang.srt.managers.hisparse_coordinator', 'sglang.srt.observability.mpu_stage_timing'}, 'Unapproved staging hook targets')
    require(not any(name in sys.modules for name in targets), 'Staging observer activated after target import')

    class Loader(importlib.abc.Loader):
        def __init__(self, original, name, origin):
            self.original, self.name, self.origin = original, name, origin

        def create_module(self, spec):
            return self.original.create_module(spec) if hasattr(self.original, 'create_module') else None

        def exec_module(self, module):
            origin = Path(self.origin).resolve()
            require(origin.is_relative_to(source_root) and hashlib.sha256(origin.read_bytes()).hexdigest() == targets[self.name], 'Frozen staging hook target changed')
            self.original.exec_module(module)
            if self.name.endswith('hisparse_coordinator'):
                patch_coordinator(module.HiSparseCoordinator)
            else:
                patch_timer(module.MPUStageForwardTimer, identity)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in targets:
                return None
            # Delegate to the already installed original031 finder so its
            # timer observer remains active before the new observer wraps it.
            spec = None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                method = getattr(finder, 'find_spec', None)
                if method is not None:
                    spec = method(fullname, path, target)
                    if spec is not None:
                        break
            require(spec is not None and spec.loader is not None and spec.origin is not None, 'Missing original staging hook target')
            spec.loader = Loader(spec.loader, fullname, spec.origin)
            return spec

    sys.meta_path.insert(0, Finder())


def validate_join(native, graph, staging, *, request_ids_in_input_order, expected_identity):
    require(len(request_ids_in_input_order) == len(set(request_ids_in_input_order)) == 14, 'Expected input row/RID order incomplete')
    require(staging and staging[0].get('type') == 'staging_observer_session' and staging[-1].get('type') == 'staging_observer_idle_flush' and staging[0].get('observer') == expected_identity, 'Missing complete actual staging observer identity/flush')
    require(not any(row.get('type') in ('staging_observer_invalid', 'original_admit_exception', 'original_collect_exception') for row in staging), 'Invalid or failed original staging observation')
    native_fw = [row for row in native if row.get('type') == 'forward']
    starts = [row for row in staging if row.get('type') == 'staging_forward_start']
    graph_fw = [row for row in graph if row.get('type') == 'forward_graph_outcome']
    require(native_fw and native[-1].get('type') == 'idle_flush' and graph[-1].get('type') == 'graph_observer_idle_flush', 'Missing original native/Graph final idle boundary')
    require(all(type(rows[-1].get('last_sequence')) is int and rows[-1]['last_sequence'] == len(native_fw) - 1 for rows in (native, graph, staging)), 'Incomplete native/Graph/staging final idle sequence')
    require(all(type(row.get('sequence')) is int for row in [*native_fw, *starts, *graph_fw]), 'Forward sequence must be an exact integer')
    require(len(native_fw) == len(starts) == len(graph_fw) and [row['sequence'] for row in native_fw] == [row['sequence'] for row in starts] == [row['sequence'] for row in graph_fw] == list(range(len(native_fw))), 'Staging/native/Graph complete sequence differs')
    timed = [row for row in staging if row.get('type') not in ('staging_observer_session', 'staging_observer_idle_flush')]
    require(all(type(row.get('monotonic_ns')) is int and row['monotonic_ns'] > 0 for row in timed), 'Invalid actual observation clock')
    members = set(request_ids_in_input_order)
    pref, dec = dict.fromkeys(request_ids_in_input_order, 0), dict.fromkeys(request_ids_in_input_order, 0)
    admit, ready = {}, {}
    for row in staging:
        if row.get('type') == 'original_admit_return' and row.get('request_id') in members:
            rid = row['request_id']
            require(rid not in admit and row.get('hisparse_staging') is True and row.get('prefill_fill_len') >= 16384, 'Missing/duplicate actual staging admit')
            admit[rid] = row
        elif row.get('type') == 'original_collect_ready_return':
            for req in row.get('ready_requests', []):
                rid = req.get('request_id')
                if rid in members:
                    require(rid not in ready and req.get('hisparse_staging') is False, 'Missing/duplicate actual ready return')
                    ready[rid] = {'monotonic_ns': row['monotonic_ns'], **req}
    require(set(admit) == set(ready) == members, 'All14 original admitted and ready RIDs required')
    full_sequences = []
    first_decode_ns = None
    for row, start, outcome in zip(native_fw, starts, graph_fw):
        require(start['request_ids'] == row['request_ids'] == outcome['request_ids'] and start['forward_mode'] == row['forward_mode'] == outcome['forward_mode'], 'Actual staging/native/Graph membership mismatch')
        ids = row['request_ids']
        if not members.intersection(ids):
            continue
        require(set(ids) <= members and row.get('success') is True, 'Foreign or failed cohort forward')
        if row['forward_mode'] == 'extend':
            for rid, count in zip(ids, row['extend_lens']):
                pref[rid] += count
        elif row['forward_mode'] == 'decode':
            require(ids == request_ids_in_input_order and pref == dict.fromkeys(request_ids_in_input_order, 16384) and len(set(dec.values())) == 1, 'Decode precedes complete ordered/synchronized14 cohort prefill')
            require(all(ready[rid]['monotonic_ns'] < start['monotonic_ns'] and admit[rid]['monotonic_ns'] <= ready[rid]['monotonic_ns'] and ready[rid]['req_pool_idx'] == admit[rid]['req_pool_idx'] for rid in ids), 'First decode precedes actual original staging-ready return')
            require(len(start['request_state']) == 14 and [req.get('request_id') for req in start['request_state']] == ids and all(req.get('hisparse_staging') is False and type(req.get('req_pool_idx')) is int and req['req_pool_idx'] == ready[req['request_id']]['req_pool_idx'] for req in start['request_state']), 'Actual decode request state/RID/pool differs or still staging')
            calls = outcome.get('model_runner_calls', [])
            require(len(calls) == 1 and calls[0].get('can_run_graph') is True and calls[0].get('actual_batch_size') == calls[0].get('cuda_graph_batch') == 14, 'Actual/captured Graph B must both14')
            for rid in ids:
                dec[rid] += 1
            full_sequences.append(row['sequence'])
            first_decode_ns = first_decode_ns or start['monotonic_ns']
        else:
            raise ValueError('Unknown measured cohort forward mode')
    require(pref == dict.fromkeys(request_ids_in_input_order, 16384) and dec == dict.fromkeys(request_ids_in_input_order, 511) and len(full_sequences) == 511, 'Complete14x16384 prefill and14x511 decode ordinal ledger missing')
    return {'status': 'passed_actual_original_staging_return_and_ordered_full14_cohort', 'request_ids_in_input_order': request_ids_in_input_order, 'prefill_tokens_per_RID': pref, 'decode_ordinals_per_RID': dec, 'actual_and_captured_B': 14, 'decode_sequences': full_sequences, 'complete_final_idle_sequence': len(native_fw) - 1, 'first_decode_monotonic_ns': first_decode_ns, 'actual_admit_events': admit, 'actual_ready_returns': ready, 'ordinal_scope': 'Output zero-based0 comes from final prefill; original decode ordinal1..511 maps output zero-based1..511.', 'scope': 'Actual original collect_ready_reqs returns joined with source-pinned finish_event.query gate and forward CPU metadata. No independent DMA completion query or timing/performance proof.'}
