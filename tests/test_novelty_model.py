"""The frozen novelty model, guarded where it can be guarded without data.

`src/graphkir2/typing/novelty_model.json` ships with the tool and is applied
unchanged to every run, because refitting it would need truth labels a user does
not have. A shipped constant that nothing checks is a shipped constant that can
be edited by accident.

These tests cover the model's arithmetic and its state rule.
"""

from __future__ import annotations

import json

import pytest

from graphkir2.typing.novelty import (
    STATE_KNOWN,
    STATE_NOVEL,
    STATE_UNRESOLVED,
    NoveltyModel,
    TSV_COLUMNS,
)


@pytest.fixture(scope="module")
def model():
    return NoveltyModel.load()


def test_the_shipped_model_loads_and_carries_its_provenance(model):
    assert model.version, "the model must be versioned; it is applied unchanged"
    assert 0.0 < model.eps < 1.0
    assert len(model.coef) == 2


def test_thresholds_are_asymmetric_by_design(model):
    """`known` is the weaker claim, so the rule keeps a wide unresolved band and a
    high bar for asserting novelty."""
    assert model.hi > 0.5, "candidate_novel must need more than a coin flip"
    assert model.lo < 0.5, "known must need more than a coin flip in the other direction"
    assert model.hi - model.lo > 0.3, (
        "the unresolved band is the point: short reads often do not settle this"
    )


def test_probability_rises_with_both_channels(model):
    """Both statistics measure evidence the called allele cannot explain, so
    the fitted coefficients must be positive in both."""
    base = model.probability(0.001, 0.001)
    more_hv = model.probability(0.5, 0.001)
    more_nv = model.probability(0.001, 0.5)
    assert more_hv > base
    assert more_nv > base
    assert 0.0 <= base <= 1.0 and 0.0 <= more_hv <= 1.0 and 0.0 <= more_nv <= 1.0


def test_probability_is_defined_at_zero_evidence(model):
    """A copy whose reads are entirely explained is the commonest input; eps
    exists so the logarithm is defined there rather than raising."""
    p = model.probability(0.0, 0.0)
    assert 0.0 <= p <= 1.0


def test_state_rule_partitions_the_probability_line(model):
    assert model.state(model.hi) == STATE_NOVEL
    assert model.state(1.0) == STATE_NOVEL
    assert model.state(model.lo) == STATE_KNOWN
    assert model.state(0.0) == STATE_KNOWN
    midpoint = (model.hi + model.lo) / 2
    assert model.state(midpoint) == STATE_UNRESOLVED


def test_json_and_dataclass_agree(model):
    """The dataclass is the only reader of the asset; a drift between them would
    apply thresholds nobody recorded."""
    import os
    from graphkir2.typing import novelty
    path = os.path.join(os.path.dirname(novelty.__file__), "novelty_model.json")
    with open(path) as fh:
        raw = json.load(fh)
    assert raw["hi"] == model.hi
    assert raw["lo"] == model.lo
    assert raw["eps"] == model.eps
    assert raw["coef"] == list(model.coef)
    assert raw["intercept"] == model.intercept


def test_report_columns_are_stable():
    """The report is a separate file from `.allele.tsv` and is parsed by column
    name downstream; reordering or renaming silently breaks that."""
    assert TSV_COLUMNS[0] == "sample"
    for required in ("gene", "called", "state", "p_novel", "u_hv", "u_nv"):
        assert required in TSV_COLUMNS
