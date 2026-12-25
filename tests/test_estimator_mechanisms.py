"""The likelihood and refinement mechanisms of graphkir2, on constructed cases.

The reads are generated from a known genotype and the question is only whether an
objective ranks that genotype first. No data, no index and no HISAT2 are needed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphkir.hisat2 import PairRead
from graphkir.msa2hisat import Variant
from graphkir.typing_mulit_allele import AlleleTyping

MISMATCH = 0.001
LOG_ODDS = math.log10((1 - MISMATCH) / MISMATCH)      # ~3.0 per disagreement


def make_variant(vid, carriers, pos, in_exon=False):
    """`carriers` is the whole allele universe as far as AlleleTyping sees it."""
    return Variant(pos=pos, typ="single", ref="SYN", val="A", id=vid,
                   allele=list(carriers), in_exon=in_exon)


def make_read(positive, negative=()):
    return PairRead(backbone="SYN", multiple=1,
                    lpv=list(positive), lnv=list(negative))


def build(reads, variants, **kwargs):
    kwargs.setdefault("no_empty", False)
    kwargs.setdefault("variant_correction", False)
    return AlleleTyping(reads, variants, **kwargs)


def score_max(typ, names):
    """sum_r max_a log10 P(r|a) -- the objective before the mixture."""
    ids = [typ.allele_to_id[n] for n in names]
    probs = np.asarray(typ.probs, dtype=float)[:, ids]
    return float(np.log10(probs.max(axis=1)).sum())


def score_mixture(typ, names):
    """sum_r log10 mean_a P(r|a) -- an equal-weight mixture over the copies."""
    ids = [typ.allele_to_id[n] for n in names]
    probs = np.asarray(typ.probs, dtype=float)[:, ids]
    return float(np.log10(probs.mean(axis=1)).sum())


# --------------------------------------------------------------------------- 1

def test_max_cannot_express_that_two_copies_are_similar():
    """Replacing a copy with a more distinct one never lowers the max score.

    The truth is {A,A}. Under max the score is identical whether the second copy
    is A itself or an allele six variants away, so the objective has no way to
    prefer the truth -- which is why the homozygous decision had to be taken by
    a pre-gate outside the score rather than by the score.
    """
    variants = [make_variant(f"s{i}", ["A", "B", "C", "D"], i, in_exon=True)
                for i in range(4)]
    for i in range(6):
        carriers = ["A"] + (["B"] if i >= 1 else []) + (["C"] if i >= 3 else [])
        variants.append(make_variant(f"d{i}", carriers, 20 + i))

    reads = [make_read([f"s{i}" for i in range(4)] + [f"d{i}" for i in range(6)])
             for _ in range(60)]
    typ = build(reads, variants)

    by_distance = [("A", 0), ("B", 1), ("C", 3), ("D", 6)]
    max_scores = [score_max(typ, ["A", p]) for p, _ in by_distance]
    mix_scores = [score_mixture(typ, ["A", p]) for p, _ in by_distance]

    # max is flat: distance from the truth costs it nothing
    assert max_scores == pytest.approx([max_scores[0]] * len(max_scores), abs=1e-9)
    # the mixture ranks the true homozygote first, and by a wide margin
    assert all(mix_scores[0] > s for s in mix_scores[1:])
    assert mix_scores[0] - max(mix_scores[1:]) > 10


# --------------------------------------------------------------------------- 2

def test_true_homozygote_is_unreachable_under_max_and_reachable_under_mixture():
    """{A,A} degenerates to the single-allele likelihood, so {A,B} always ties
    or beats it -- the reason the refinement stage had to take the mixture too."""
    variants = [make_variant("s1", ["A", "B"], 0, in_exon=True),
                make_variant("s2", ["A", "B"], 1, in_exon=True),
                make_variant("ia", ["A"], 10),
                make_variant("ib", ["B"], 11)]
    reads = [make_read(["s1", "s2", "ia"], ["ib"]) for _ in range(60)]
    typ = build(reads, variants)

    assert score_max(typ, ["A", "B"]) >= score_max(typ, ["A", "A"]) - 1e-9
    assert score_mixture(typ, ["A", "A"]) > score_mixture(typ, ["A", "B"])


# --------------------------------------------------------------------------- 3

@pytest.mark.parametrize("n_disagreements", [1, 2, 4, 8, 16])
def test_outlier_term_bounds_one_read_at_log10_of_one_over_eps(n_disagreements):
    """Without the outlier term a single read's influence grows without limit;
    with it, no read can move the genotype log-odds by more than log10(1/eps)."""
    eps = 0.01
    variants = [make_variant(f"c{i}", ["A", "B"], i) for i in range(4)]
    variants += [make_variant(f"d{i}", ["B"], 100 + i)
                 for i in range(n_disagreements)]
    reads = [make_read([f"c{i}" for i in range(4)]) for _ in range(30)]
    reads.append(make_read([f"d{i}" for i in range(n_disagreements)]))

    def outlier_contribution(outlier_prob):
        typ = build(reads, variants, outlier_prob=outlier_prob,
                    mixture_likelihood=True)
        pair_a = np.array([[typ.allele_to_id["A"]] * 2])
        pair_b = np.array([[typ.allele_to_id["B"]] * 2])
        return float(typ.mixtureLogProb(pair_b)[-1, 0]
                     - typ.mixtureLogProb(pair_a)[-1, 0])

    unbounded = outlier_contribution(0.0)
    bounded = outlier_contribution(eps)

    # without the term the contribution tracks the number of disagreements
    assert unbounded == pytest.approx(n_disagreements * LOG_ODDS, rel=0.01)
    # with it, the cap is exact and independent of how bad the read is
    assert bounded <= math.log10(1 / eps) + 1e-6


def test_outlier_bound_does_not_depend_on_how_incompatible_the_read_is():
    """The point of the bound is that it is flat. One read disagreeing at 16
    positions must not count more than one disagreeing at 4."""
    eps = 0.01
    contributions = []
    for n in (4, 16):
        variants = [make_variant(f"c{i}", ["A", "B"], i) for i in range(4)]
        variants += [make_variant(f"d{i}", ["B"], 100 + i) for i in range(n)]
        reads = [make_read([f"c{i}" for i in range(4)]) for _ in range(30)]
        reads.append(make_read([f"d{i}" for i in range(n)]))
        typ = build(reads, variants, outlier_prob=eps, mixture_likelihood=True)
        pair_a = np.array([[typ.allele_to_id["A"]] * 2])
        pair_b = np.array([[typ.allele_to_id["B"]] * 2])
        contributions.append(float(typ.mixtureLogProb(pair_b)[-1, 0]
                                   - typ.mixtureLogProb(pair_a)[-1, 0]))
    assert contributions[0] == pytest.approx(contributions[1], abs=1e-6)


# --------------------------------------------------------------------------- 4

def test_intron_count_outvotes_exon_evidence_until_the_class_decision_is_confined():
    """Two decisive exonic positions against twelve noisy intronic ones.

    Scored together the intronic bulk wins and the wrong protein class is
    chosen; restricted to exons the right one is.
    """
    variants = [make_variant("e1", ["A"], 0, in_exon=True),
                make_variant("e2", ["A"], 1, in_exon=True)]
    variants += [make_variant(f"i{i}", ["B"], 10 + i) for i in range(12)]
    reads = [make_read(["e1", "e2"] + [f"i{i}" for i in range(12)])
             for _ in range(50)]

    all_variants = build(reads, variants)
    assert score_max(all_variants, ["B"]) > score_max(all_variants, ["A"])

    exon_variants = [v for v in variants if v.in_exon]
    exon_reads = [make_read(["e1", "e2"]) for _ in range(50)]
    exon_only = build(exon_reads, exon_variants)
    assert "A" in exon_only.allele_to_id
    # B carries no exonic variant, so it is not even a candidate on exons alone
    assert score_max(exon_only, ["A"]) > -1.0
