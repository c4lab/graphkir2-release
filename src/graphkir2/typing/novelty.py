"""Report whether each called copy is the database allele it is named after.

graphkir2 can only name alleles that exist in its index, so when the true allele
is absent from IPD-KIR the caller returns the nearest record and says nothing
about the distance.

This module adds the missing statement. For each called copy it emits a
score between 0 and 1 for the copy departing from its named record, and one of

    candidate_novel   the evidence says it departs
    known             the evidence says it does not
    unresolved        the evidence does not settle it

**Most copies get `unresolved`, and that is the intended behaviour**: short reads
often do not settle the question. The two asserted states are not symmetric.
`candidate_novel` needs positive evidence, while `known` is the weaker claim and
should be read with care.

## Evidence

Two statistics, both from the typing JSON the pipeline already writes -- no
pileup, no BAM, no MSA. For a gene with called genotype S:

    A(a)   = {v.id : a in v.allele}            variants the allele carries
    pos(r) = set(r.lpv) | set(r.rpv)           variants the read shows
    w(r,a) = P(r|a) / sum_{a' in S} P(r|a')    the model's own mixture posterior

    U_hv(a)  unexplained observations that ARE in the index, over index
             observations -- a known polymorphism assigned to the wrong allele
    U_nv(a)  observations at positions no IPD-KIR allele varies at, over all
             observations -- HISAT2 gives these ids beginning `nv`

The posterior weighting is what makes this usable at KIR copy numbers.
`graphkir/novel_discover.py` skips read groups assigned to more than one allele,
which discards most of the evidence.

The two channels are kept separate because `U_nv` is far less
contaminated by CDS-only index records, which have no introns and so make every
intronic observation unexplained by construction.

## Scope

The model is frozen (`novelty_model.json`) because refitting needs truth labels
and a user has none. It is a logistic regression fitted on 815 called copies
from 44 HPRC Release 1 donors, with labels from SKIRT annotations of their
assemblies. The README section "How the novelty model was trained" gives the
data, labels, fit, thresholds and limits. Treat `p_novel` as an evidence score,
not as a transferable probability.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
from dataclasses import dataclass, asdict

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "novelty_model.json")

STATE_NOVEL = "candidate_novel"
STATE_KNOWN = "known"
STATE_UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class NoveltyModel:
    """The shipped logistic model and its two assertion thresholds."""

    eps: float
    intercept: float
    coef: tuple[float, float]
    hi: float
    lo: float
    version: str

    @classmethod
    def load(cls, path: str | None = None) -> "NoveltyModel":
        with open(path or _MODEL_PATH) as fh:
            raw = json.load(fh)
        return cls(
            eps=float(raw["eps"]),
            intercept=float(raw["intercept"]),
            coef=(float(raw["coef"][0]), float(raw["coef"][1])),
            hi=float(raw["hi"]),
            lo=float(raw["lo"]),
            version=str(raw.get("version", "unknown")),
        )

    def probability(self, u_hv: float, u_nv: float) -> float:
        eta = (self.intercept
               + self.coef[0] * math.log(u_hv + self.eps)
               + self.coef[1] * math.log(u_nv + self.eps))
        eta = max(-30.0, min(30.0, eta))
        return 1.0 / (1.0 + math.exp(-eta))

    def state(self, p: float) -> str:
        if p >= self.hi:
            return STATE_NOVEL
        if p <= self.lo:
            return STATE_KNOWN
        return STATE_UNRESOLVED


@dataclass(frozen=True)
class CopyNovelty:
    """One called copy, its evidence, and what the model says about it."""

    sample: str
    backbone: str
    gene: str
    called: str
    u_hv: float
    u_nv: float
    eff_reads: float
    pos_obs: float
    p_novel: float
    state: str


TSV_COLUMNS = ("sample", "gene", "called", "backbone", "state", "p_novel",
               "u_hv", "u_nv", "eff_reads", "pos_obs")


def _gene_of(allele: str) -> str:
    return allele.split("*")[0] if "*" in allele else allele


def score_sample(
    variant_json: str,
    called_alleles: list[str],
    sample: str,
    model: NoveltyModel | None = None,
    multi_map_mode: str = "likelihood",
) -> list[CopyNovelty]:
    """Score every called copy of one sample.

    `multi_map_mode` defaults to the shipped mapping default, so the posterior
    used here is the one the typing stage actually used.
    """
    import numpy as np
    from graphkir.kir_typing import TypingWithPosNegAllele
    from graphkir.typing_mulit_allele import AlleleTyping

    model = model or NoveltyModel.load()
    typing_model = TypingWithPosNegAllele(variant_json,
                                          multi_map_mode=multi_map_mode)
    out: list[CopyNovelty] = []

    for backbone, reads in typing_model._gene_reads.items():
        variants = typing_model._gene_variants[backbone]
        typ = AlleleTyping(reads, variants, no_empty=False)
        here = [a for a in called_alleles if a in typ.allele_to_id]
        if not here:
            continue

        probs = np.asarray(typ.probs, dtype=float)
        if probs.size and probs.max() <= 0.0:          # stored in log space
            probs = np.exp(probs)
        sub = probs[:, [typ.allele_to_id[a] for a in here]]
        denom = sub.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        weights = sub / denom

        carries = {a: {v.id for v in variants if a in (v.allele or [])}
                   for a in here}
        pos_sets = [set(r.lpv or []) | set(r.rpv or []) for r in reads]
        nv_sets = [{v for v in p if v.startswith("nv")} for p in pos_sets]
        pos_n = np.array([len(p) for p in pos_sets], dtype=float)
        hv_n = np.array([len(p) - len(nv) for p, nv in zip(pos_sets, nv_sets)],
                        dtype=float)
        nv_n = np.array([len(nv) for nv in nv_sets], dtype=float)

        for k, allele in enumerate(here):
            own = carries[allele]
            unexp_hv = np.array(
                [len((p - own) - nv) for p, nv in zip(pos_sets, nv_sets)],
                dtype=float)
            w = weights[:, k]
            tot = float((w * pos_n).sum())
            tot_hv = float((w * hv_n).sum())
            u_hv = float((w * unexp_hv).sum()) / tot_hv if tot_hv > 0 else 0.0
            u_nv = float((w * nv_n).sum()) / tot if tot > 0 else 0.0
            p = model.probability(u_hv, u_nv)
            out.append(CopyNovelty(
                sample=sample,
                backbone=backbone,
                gene=_gene_of(allele),
                called=allele,
                u_hv=u_hv,
                u_nv=u_nv,
                eff_reads=float(w.sum()),
                pos_obs=tot,
                p_novel=p,
                state=model.state(p),
            ))
    return out


def write_tsv(rows: list[CopyNovelty], path: str) -> None:
    """One row per called copy. This cannot live in `.allele.tsv`, which holds
    one row per *sample* with the alleles joined into a single field."""
    from graphkir.disclaimer import writeDisclaimer

    with open(path, "w", newline="") as fh:
        writeDisclaimer(fh)
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(TSV_COLUMNS)
        for row in rows:
            d = asdict(row)
            writer.writerow([
                d["sample"], d["gene"], d["called"], d["backbone"], d["state"],
                f"{d['p_novel']:.4f}", f"{d['u_hv']:.6f}", f"{d['u_nv']:.6f}",
                f"{d['eff_reads']:.2f}", f"{d['pos_obs']:.2f}",
            ])


def read_called_alleles(allele_tsv: str) -> dict[str, list[str]]:
    """{sample: [allele, ...]} from a `.allele.tsv`, per-sample or cohort."""
    return {s: a for s, (a, _) in _read_called(allele_tsv).items()}


def _read_called(allele_tsv: str) -> dict[str, tuple[list[str], str | None]]:
    """{sample: (alleles, variant_json_or_None)}.

    Harness tables carry an `id` column. The pipeline's own `.allele.tsv` carries
    only `name` -- the typing output's path prefix -- and until 2026-10-07 those
    rows were skipped, so a single-sample `graphkir2 --r1` run wrote an empty
    novelty table without saying so (found by the CRAM rehearsal). For `name`
    rows the typing JSON is the name up to `.variant` plus `.variant.json`, and a
    one-row file takes its sample id from the file name.
    """
    from graphkir.disclaimer import openResult

    with openResult(allele_tsv) as fh:
        rows = list(csv.DictReader(fh, delimiter="	"))
    stem = os.path.basename(allele_tsv)
    stem = stem[:-len(".allele.tsv")] if stem.endswith(".allele.tsv") else stem
    out: dict[str, tuple[list[str], str | None]] = {}
    for row in rows:
        alleles = [a for a in (row.get("alleles") or "").split("_") if "*" in a]
        sample = (row.get("id") or "").strip()
        if sample:
            out[sample] = (alleles, None)
            continue
        name = (row.get("name") or "").strip()
        if not name:
            continue
        hint = (name.split(".variant")[0] + ".variant.json") if ".variant" in name else None
        sample = stem if len(rows) == 1 else os.path.basename(name).split(".")[0]
        out[sample] = (alleles, hint)
    return out


def find_variant_json(search_dir: str, sample: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(search_dir, f"{sample}.*.variant.json")))
    return hits[0] if hits else None


def run(allele_tsv: str, search_dir: str, output_tsv: str,
        model: NoveltyModel | None = None,
        multi_map_mode: str = "likelihood") -> int:
    """Score every sample in `allele_tsv` and write one combined table.

    Returns the number of copies scored. Samples whose typing JSON cannot be
    found are skipped and named in the raised error rather than dropped
    silently; a table with calls but no scored copy is an error, because an
    empty novelty report is otherwise indistinguishable from a sample with no
    calls.
    """
    model = model or NoveltyModel.load()
    rows: list[CopyNovelty] = []
    missing: list[str] = []
    called = _read_called(allele_tsv)
    for sample, (alleles, hint) in called.items():
        variant_json = hint if hint and os.path.exists(hint) else find_variant_json(search_dir, sample)
        if not variant_json:
            missing.append(sample)
            continue
        rows.extend(score_sample(variant_json, alleles, sample, model=model,
                                 multi_map_mode=multi_map_mode))
    write_tsv(rows, output_tsv)
    n_called = sum(len(a) for a, _ in called.values())
    if missing or (n_called and not rows):
        raise RuntimeError(
            f"novelty report incomplete: {len(rows)} of {n_called} called copies "
            f"scored; no typing JSON for {missing or 'any sample'}")
    return len(rows)
