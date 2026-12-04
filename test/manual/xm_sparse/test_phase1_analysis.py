"""Portable phase-1 pairing contracts; fixtures are not GPU measurements."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest


ROOT = Path(__file__).resolve().parents[3]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmark" / "xm_sparse" / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A = load("phase1_pair_analysis", "analyze.py")
CLIENT = load("phase1_pair_client", "client_paired_effects.py")

ARMS = (
    "baseline",
    "fused-resident-full",
    "gpucommand-on-demand",
    "gpucommand-prefetch",
    "gpucommand-combined-resident-full",
    "gpucommand-combined-resident-full-protected",
)
PAIRS = (
    (ARMS[0], ARMS[1]),
    (ARMS[0], ARMS[2]),
    (ARMS[2], ARMS[3]),
    (ARMS[3], ARMS[4]),
    (ARMS[1], ARMS[4]),
    (ARMS[4], ARMS[5]),
    (ARMS[0], ARMS[4]),
    (ARMS[0], ARMS[5]),
)


def client_rows(arms=ARMS):
    return [
        {
            "arm": arm,
            "input_len": 16384,
            "client_concurrency": 4,
            "repeat": repeat,
            "graph_enabled": True,
            "http_mean_tbt_ms": 100 - 10 * index - repeat,
            "request_tpot_ms": 125 - 10 * index - repeat,
            "client_ttft_ms": 2500 + repeat,
            "complete_output_tokens_per_s": 160 + 5 * index + repeat,
            "request_rows_exact_text": ["frozen row " + str(i) for i in range(4)],
        }
        for repeat in range(3)
        for index, arm in enumerate(arms)
    ]


def scheduler_rows(arms=ARMS):
    return [
        {
            "arm": arm,
            "input_len": 16384,
            "client_concurrency": 4,
            "repeat": repeat,
            "graph_enabled": True,
            "_intervals": {
                (tuple(range(4)), (ordinal,) * 4): {
                    "gap_ms": 100 - 10 * index - repeat,
                    "actual_batch_size": 4,
                }
                for ordinal in range(1, 21)
            },
        }
        for repeat in range(3)
        for index, arm in enumerate(arms)
    ]


def test_explicit_six_arm_HTTP_pairs_have_three_independent_repeats():
    metrics, effects = CLIENT.paired_effects(client_rows(), arms=ARMS, pairs=PAIRS)
    assert len(metrics) == 6
    assert len(effects) == 16
    assert {row["arm"] for row in metrics} == set(ARMS)
    assert all(row["repeats"] == 3 for row in metrics)
    assert {(row["baseline"], row["changed"]) for row in effects} == set(PAIRS)
    assert all(row["repeats"] == 3 and row["df"] == 2 for row in effects)
    assert all(len(row["paired_repeat_values_percent"]) == 3 for row in effects)
    first = next(
        row
        for row in effects
        if row["baseline"] == ARMS[0]
        and row["changed"] == ARMS[1]
        and row["metric"] == "http_mean_tbt_ms"
    )
    expected = [10 / (100 - repeat) * 100 for repeat in range(3)]
    assert first["paired_repeat_values_percent"] == pytest.approx(expected)
    assert first["paired_repeat_reduction_percent"] == pytest.approx(sum(expected) / 3)


def test_explicit_scheduler_pairs_match_cohort_and_output_ordinals():
    rows, summaries = A.same_batch_pairs(scheduler_rows(), comparisons=PAIRS)
    assert len(rows) == 24
    assert len(summaries) == 8
    assert {(row["baseline"], row["changed"]) for row in summaries} == set(PAIRS)
    assert all(row["actual_batch_size"] == 4 for row in rows)
    assert all(row["matched_intervals"] == 20 and row["eligible"] for row in rows)
    assert all(row["paired_repeats"] == 3 for row in summaries)
    assert all(
        row["launch_gap_reduction_percent"]["confidence_interval_95"] is not None
        for row in summaries
    )


def test_scheduler_same_batch_with_different_requests_is_unpaired():
    rows = scheduler_rows()[:2]
    rows[1]["_intervals"] = {
        (tuple(range(4, 8)), ordinal): value
        for (_, ordinal), value in rows[1]["_intervals"].items()
    }
    paired, summary = A.same_batch_pairs(rows, comparisons=[PAIRS[0]])
    assert paired == summary == []


@pytest.mark.parametrize(
    "change", ["missing_arm", "missing_repeat", "duplicate", "text"]
)
def test_explicit_HTTP_formal_pairs_reject_incomplete_or_changed_cohorts(change):
    rows = client_rows()
    if change == "missing_arm":
        rows.pop()
    elif change == "missing_repeat":
        rows = [row for row in rows if row["repeat"] != 2]
    elif change == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    else:
        rows[0]["request_rows_exact_text"][0] = "different frozen row"
    with pytest.raises(ValueError):
        CLIENT.paired_effects(rows, arms=ARMS, pairs=PAIRS)


def test_duplicate_scheduler_arm_in_one_repeat_is_rejected():
    rows = scheduler_rows()
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="Duplicate"):
        A.same_batch_pairs(rows, comparisons=PAIRS)


@pytest.mark.parametrize(
    "pairs",
    [
        "baseline:fused-resident-full",
        ["baseline"],
        [("baseline",)],
        [("baseline", "fused-resident-full", "extra")],
        [("baseline", "baseline")],
        [("baseline", "")],
        [("baseline", None)],
        [PAIRS[0], PAIRS[0]],
    ],
)
def test_malformed_or_duplicate_pair_contract_is_rejected(pairs):
    with pytest.raises(ValueError):
        CLIENT.paired_effects(client_rows(), arms=ARMS, pairs=pairs)
    with pytest.raises(ValueError):
        A.same_batch_pairs(scheduler_rows(), comparisons=pairs)


@pytest.mark.parametrize(
    "arms", ["baseline", [], ["baseline", "baseline"], ["baseline", None]]
)
def test_invalid_explicit_HTTP_arm_contract_is_rejected(arms):
    with pytest.raises(ValueError):
        CLIENT.paired_effects(client_rows(), arms=arms, pairs=PAIRS)


def test_HTTP_pair_outside_declared_arms_is_rejected():
    with pytest.raises(ValueError):
        CLIENT.paired_effects(
            client_rows(), arms=ARMS, pairs=[("baseline", "unregistered")]
        )


def test_phase1_explicit_four_metric_effects_cover_HTTP_TTFT_and_throughput():
    names = (
        "http_mean_tbt_ms",
        "request_tpot_ms",
        "client_ttft_ms",
        "complete_output_tokens_per_s",
    )
    _, effects = CLIENT.paired_effects(
        client_rows(), arms=ARMS, pairs=PAIRS, effect_metrics=names
    )
    assert len(effects) == len(PAIRS) * len(names)
    assert {row["metric"] for row in effects} == set(names)
    assert all(row["repeats"] == 3 and row["df"] == 2 for row in effects)


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("http_mean_tbt_ms", [10 / (70 - r) * 100 for r in range(3)]),
        ("request_tpot_ms", [10 / (95 - r) * 100 for r in range(3)]),
        ("client_ttft_ms", [0, 0, 0]),
        ("complete_output_tokens_per_s", [-5 / (175 + r) * 100 for r in range(3)]),
    ],
)
def test_same_prefetch_fusion_pair_has_three_HTTP_repeat_effects(metric, expected):
    _, effects = CLIENT.paired_effects(
        client_rows(), arms=ARMS, pairs=PAIRS, effect_metrics=[metric]
    )
    result = next(
        row
        for row in effects
        if (row["baseline"], row["changed"]) == (ARMS[3], ARMS[4])
    )
    assert result["metric"] == metric
    assert result["repeats"] == 3 and result["df"] == 2
    assert result["paired_repeat_values_percent"] == pytest.approx(expected)
    assert result["paired_repeat_reduction_percent"] == pytest.approx(sum(expected) / 3)


def test_same_prefetch_fusion_pair_matches_twenty_B4_intervals_per_repeat():
    rows, summaries = A.same_batch_pairs(scheduler_rows(), comparisons=PAIRS)
    rows = [
        row
        for row in rows
        if (row["baseline"], row["changed"]) == (ARMS[3], ARMS[4])
    ]
    result = next(
        row
        for row in summaries
        if (row["baseline"], row["changed"]) == (ARMS[3], ARMS[4])
    )
    assert {row["repeat"] for row in rows} == {0, 1, 2}
    assert all(row["actual_batch_size"] == 4 for row in rows)
    assert all(row["matched_intervals"] == 20 and row["eligible"] for row in rows)
    expected = [10 / (70 - repeat) * 100 for repeat in range(3)]
    for row in rows:
        repeat = row["repeat"]
        assert row["baseline_mean_launch_gap_ms"] == 70 - repeat
        assert row["changed_mean_launch_gap_ms"] == 60 - repeat
        assert row["launch_gap_reduction_percent"] == pytest.approx(expected[repeat])
    assert result["paired_repeats"] == 3
    assert result["launch_gap_reduction_percent"]["mean"] == pytest.approx(
        sum(expected) / 3
    )


def test_plot_calls_include_eight_pairs_and_same_prefetch_fusion_label(
    tmp_path, monkeypatch
):
    """Cover plot calls with synthetic rows; this is not a rendered-plot check."""
    matplotlib = ModuleType("matplotlib")
    pyplot = ModuleType("matplotlib.pyplot")
    figure, axis = MagicMock(), MagicMock()
    matplotlib.use = MagicMock()
    pyplot.subplots = MagicMock(return_value=(figure, axis))
    pyplot.close = MagicMock()
    matplotlib.pyplot = pyplot
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    rows, summaries = A.same_batch_pairs(scheduler_rows(), comparisons=PAIRS)
    report = {
        "paired_repeat_rows": rows,
        "rows": [],
        "same_actual_batch_comparisons": summaries,
        "observed_stable_capacity_points": [],
    }
    A.write_outputs(report, tmp_path, plot=True)
    positions, labels = axis.set_yticks.call_args.args
    assert list(positions) == list(range(8))
    assert len(labels) == 8
    label = f"{ARMS[3]} → {ARMS[4]} | 16K, B=4"
    assert label in labels
    positions, values = axis.barh.call_args.args
    assert list(positions) == list(range(8))
    expected = sum(10 / (70 - repeat) * 100 for repeat in range(3)) / 3
    assert values[labels.index(label)] == pytest.approx(expected)
    assert [call.args[0].name for call in figure.savefig.call_args_list] == [
        "same-batch-effects.png",
        "same-batch-effects.svg",
    ]
    matplotlib.use.assert_called_once_with("Agg")
    pyplot.close.assert_called_once_with(figure)
    assert (tmp_path / "analysis.json").is_file()
    assert (tmp_path / "paired-repeats.csv").is_file()


@pytest.mark.parametrize(
    "metrics",
    [[], "http_mean_tbt_ms", [None], ["invalid_metric"], ["http_mean_tbt_ms"] * 2],
)
def test_invalid_explicit_effect_metric_contract_is_rejected(metrics):
    with pytest.raises(ValueError):
        CLIENT.paired_effects(
            client_rows(), arms=ARMS, pairs=PAIRS, effect_metrics=metrics
        )


def test_legacy_HTTP_defaults_are_unchanged():
    rows = client_rows(CLIENT.ARMS)
    implicit = CLIENT.paired_effects(rows)
    explicit = CLIENT.paired_effects(rows, arms=CLIENT.ARMS, pairs=CLIENT.PAIRS)
    assert implicit == explicit
    assert len(implicit[0]) == 6 and len(implicit[1]) == 16


def test_legacy_scheduler_default_keeps_partial_single_repeat_analysis():
    rows = scheduler_rows(("baseline", "fused"))[:2]
    implicit = A.same_batch_pairs(rows)
    explicit = A.same_batch_pairs(rows, comparisons=[("baseline", "fused")])
    assert implicit == explicit
    assert len(implicit[0]) == 1
    assert implicit[1][0]["paired_repeats"] == 1
    assert (
        implicit[1][0]["launch_gap_reduction_percent"]["confidence_interval_95"] is None
    )
