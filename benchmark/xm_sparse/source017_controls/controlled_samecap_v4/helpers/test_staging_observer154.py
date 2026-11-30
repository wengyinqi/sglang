"""Diagnostic observer guards: exact original semantics and honest invalid evidence."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import xm_staging_observer157 as OBS


@pytest.fixture(autouse=True)
def reset_state():
    OBS.EVENTS.clear()
    OBS.ERRORS.clear()
    OBS.INVALID = False
    yield
    OBS.EVENTS.clear()
    OBS.ERRORS.clear()
    OBS.INVALID = False


def req():
    return SimpleNamespace(rid='rid0', req_pool_idx=0, hisparse_staging=False, fill_ids=[1] * 16384)


def coordinator(*, admit_error=None, collect_error=None):
    request = req()
    result = [request]
    calls = {'admit': 0, 'collect': 0, 'query': 0}
    returned = object()
    class Coordinator:
        def admit_request_into_staging(self, current):
            calls['admit'] += 1
            if admit_error:
                raise admit_error
            current.hisparse_staging = True
            return returned
        def collect_ready_reqs(self):
            calls['collect'] += 1
            calls['query'] += 1  # Represents only the original event gate.
            if collect_error:
                raise collect_error
            request.hisparse_staging = False
            return result
    OBS.patch_coordinator(Coordinator)
    return Coordinator(), request, result, returned, calls


def test_coordinator_original_once_return_identity_and_no_extra_event_query():
    current, request, ready, returned, calls = coordinator()
    assert current.admit_request_into_staging(request) is returned
    assert current.collect_ready_reqs() is ready
    assert calls == {'admit': 1, 'collect': 1, 'query': 1}
    assert [row['type'] for row in OBS.EVENTS] == ['original_admit_return', 'original_collect_ready_return']
    assert request.hisparse_staging is False


@pytest.mark.parametrize('which', ['admit', 'collect'])
def test_original_exception_same_object_propagates_once(which):
    error = RuntimeError('original error')
    current, request, _, _, calls = coordinator(**{which + '_error': error})
    with pytest.raises(RuntimeError) as raised:
        current.admit_request_into_staging(request) if which == 'admit' else current.collect_ready_reqs()
    assert raised.value is error and calls[which] == 1


@pytest.mark.parametrize('which', ['admit', 'collect'])
def test_overflow_does_not_change_original_return_or_call_count(monkeypatch, which):
    monkeypatch.setattr(OBS, 'MAX_EVENTS', 0)
    current, request, ready, returned, calls = coordinator()
    assert (current.admit_request_into_staging(request) if which == 'admit' else current.collect_ready_reqs()) is (returned if which == 'admit' else ready)
    assert calls[which] == 1 and OBS.INVALID is True


@pytest.mark.parametrize('which', ['admit', 'collect'])
def test_overflow_does_not_replace_original_exception(monkeypatch, which):
    monkeypatch.setattr(OBS, 'MAX_EVENTS', 0)
    error = RuntimeError('original')
    current, request, _, _, calls = coordinator(**{which + '_error': error})
    with pytest.raises(RuntimeError) as raised:
        current.admit_request_into_staging(request) if which == 'admit' else current.collect_ready_reqs()
    assert raised.value is error and calls[which] == 1 and OBS.INVALID


@pytest.mark.parametrize('which', ['admit', 'collect'])
def test_metadata_failure_keeps_original_return(monkeypatch, which):
    monkeypatch.setattr(OBS, 'req_metadata', lambda request: (_ for _ in ()).throw(ValueError('metadata')))
    current, request, ready, returned, calls = coordinator()
    assert (current.admit_request_into_staging(request) if which == 'admit' else current.collect_ready_reqs()) is (returned if which == 'admit' else ready)
    assert calls[which] == 1 and OBS.INVALID


def timer(tmp_path, *, error=None):
    calls = {'enter': 0, 'exit': 0, 'flush': 0}
    returned = object()
    class Timer:
        def __init__(self):
            self.path = tmp_path / 'forward-0.jsonl'
            self._sequence = 0
        @contextmanager
        def wrap(self, batch):
            calls['enter'] += 1
            try:
                if error:
                    raise error
                yield
            finally:
                calls['exit'] += 1
                self._sequence += 1
        def flush_idle(self):
            calls['flush'] += 1
            return returned
    OBS.patch_timer(Timer, {'kind': 'CPU_fixture_only'})
    return Timer(), calls, returned


def batch():
    return SimpleNamespace(forward_mode=SimpleNamespace(name='DECODE'), reqs=[req()])


def test_timer_once_flush_return_and_original_context_exception_identity(tmp_path):
    error = RuntimeError('context error')
    current, calls, returned = timer(tmp_path, error=error)
    with pytest.raises(RuntimeError) as raised:
        with current.wrap(batch()):
            pass
    assert raised.value is error and calls['enter'] == calls['exit'] == 1
    assert current.flush_idle() is returned and calls['flush'] == 1


def test_timer_overflow_cannot_prevent_original_wrap(tmp_path, monkeypatch):
    monkeypatch.setattr(OBS, 'MAX_EVENTS', 0)
    current, calls, returned = timer(tmp_path)
    with current.wrap(batch()):
        pass
    assert calls['enter'] == calls['exit'] == 1 and OBS.INVALID
    assert current.flush_idle() is returned
    rows = [json.loads(line) for line in (tmp_path / 'staging157-forward-0.ndjson').read_text().splitlines()]
    assert any(row['type'] == 'staging_observer_invalid' for row in rows)


def test_timer_metadata_failure_cannot_prevent_original_wrap(tmp_path, monkeypatch):
    monkeypatch.setattr(OBS, 'req_metadata', lambda request: (_ for _ in ()).throw(ValueError('metadata')))
    current, calls, returned = timer(tmp_path)
    with current.wrap(batch()):
        pass
    assert calls['enter'] == calls['exit'] == 1 and OBS.INVALID
    assert current.flush_idle() is returned


def test_idle_IO_failure_keeps_original_return_and_invalidates_evidence(tmp_path, monkeypatch):
    current, calls, returned = timer(tmp_path)
    with current.wrap(batch()):
        pass
    monkeypatch.setattr(Path, 'open', lambda *args, **kwargs: (_ for _ in ()).throw(OSError('IO')))
    assert current.flush_idle() is returned and calls['flush'] == 1 and OBS.INVALID


def fixture():
    ids = [f'rid{index}' for index in range(14)]
    identity = {'kind': 'CPU_fixture_only'}
    native = [{'type': 'session'}]
    graph = [{'type': 'graph_observer_session'}]
    staging = [{'type': 'staging_observer_session', 'observer': identity}]
    sequence = 0
    for index, rid in enumerate(ids):
        for chunk in range(4):
            row = {'type': 'forward', 'sequence': sequence, 'forward_mode': 'extend', 'request_ids': [rid], 'extend_lens': [4096], 'success': True}
            native.append(row)
            graph.append({'type': 'forward_graph_outcome', **{key: row[key] for key in ('sequence', 'forward_mode', 'request_ids')}})
            staging.append({'type': 'staging_forward_start', 'sequence': sequence, 'monotonic_ns': sequence + 1, 'forward_mode': 'extend', 'request_ids': [rid]})
            sequence += 1
        staging.extend([{'type': 'original_admit_return', 'request_id': rid, 'req_pool_idx': index, 'hisparse_staging': True, 'prefill_fill_len': 16384, 'monotonic_ns': sequence}, {'type': 'original_collect_ready_return', 'monotonic_ns': sequence + 1, 'ready_requests': [{'request_id': rid, 'req_pool_idx': index, 'hisparse_staging': False}]}])
    for ordinal in range(511):
        row = {'type': 'forward', 'sequence': sequence, 'forward_mode': 'decode', 'request_ids': ids, 'extend_lens': None, 'success': True}
        native.append(row)
        graph.append({'type': 'forward_graph_outcome', **{key: row[key] for key in ('sequence', 'forward_mode', 'request_ids')}, 'model_runner_calls': [{'can_run_graph': True, 'actual_batch_size': 14, 'cuda_graph_batch': 14}]})
        staging.append({'type': 'staging_forward_start', 'sequence': sequence, 'monotonic_ns': sequence + 100, 'forward_mode': 'decode', 'request_ids': ids, 'request_state': [{'request_id': rid, 'req_pool_idx': index, 'hisparse_staging': False} for index, rid in enumerate(ids)]})
        sequence += 1
    native.append({'type': 'idle_flush', 'last_sequence': sequence - 1})
    graph.append({'type': 'graph_observer_idle_flush', 'last_sequence': sequence - 1})
    staging.append({'type': 'staging_observer_idle_flush', 'last_sequence': sequence - 1})
    return native, graph, staging, ids, identity


def test_full14_ready_prefill_capturedB_and_original511_ordinal_join():
    native, graph, staging, ids, identity = fixture()
    result = OBS.validate_join(native, graph, staging, request_ids_in_input_order=ids, expected_identity=identity)
    assert result['actual_and_captured_B'] == 14 and len(result['decode_sequences']) == 511
    assert result['decode_ordinals_per_RID'] == dict.fromkeys(ids, 511)


@pytest.mark.parametrize('change', ['prefill', 'ready_missing', 'ready_late', 'staging_flag', 'input_order', 'captured_B', 'actual_B', 'ordinal', 'invalid', 'native_idle', 'Graph_idle', 'staging_idle', 'missing_idle_sequence', 'bool_sequence', 'state_RID', 'state_pool', 'invalid_clock'])
def test_incomplete_or_changed_observer_cannot_prove_cohort(change):
    native, graph, staging, ids, identity = fixture()
    if change == 'prefill':
        native[1]['extend_lens'] = [4095]
    elif change == 'ready_missing':
        staging[:] = [row for row in staging if row.get('type') != 'original_collect_ready_return']
    elif change == 'ready_late':
        next(row for row in staging if row.get('type') == 'original_collect_ready_return')['monotonic_ns'] = 10**12
    elif change == 'staging_flag':
        next(row for row in staging if row.get('forward_mode') == 'decode')['request_state'][0]['hisparse_staging'] = True
    elif change == 'input_order':
        ids = ids[::-1]
    elif change == 'captured_B':
        next(row for row in graph if row.get('forward_mode') == 'decode')['model_runner_calls'][0]['cuda_graph_batch'] = 15
    elif change == 'actual_B':
        next(row for row in native if row.get('forward_mode') == 'decode')['request_ids'] = ids[:-1]
    elif change == 'ordinal':
        native.pop(-2)
    elif change == 'native_idle':
        native[-1]['last_sequence'] -= 1
    elif change == 'Graph_idle':
        graph[-1]['last_sequence'] -= 1
    elif change == 'staging_idle':
        staging[-1]['last_sequence'] -= 1
    elif change == 'missing_idle_sequence':
        del staging[-1]['last_sequence']
    elif change == 'bool_sequence':
        native[1]['sequence'] = False
    elif change == 'state_RID':
        next(row for row in staging if row.get('forward_mode') == 'decode')['request_state'][0]['request_id'] = 'foreign'
    elif change == 'state_pool':
        next(row for row in staging if row.get('forward_mode') == 'decode')['request_state'][0]['req_pool_idx'] = 1000
    elif change == 'invalid_clock':
        next(row for row in staging if row.get('type') == 'original_admit_return')['monotonic_ns'] = -1
    else:
        staging.insert(-1, {'type': 'staging_observer_invalid'})
    with pytest.raises(ValueError):
        OBS.validate_join(native, graph, staging, request_ids_in_input_order=ids, expected_identity=identity)
