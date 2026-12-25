"""Run a `GraphKir2RunConfig` end to end.

The config is executed through the pipeline in `graphkir.main` rather than by
reimplementing the stages. The graphkir2 likelihood and refinement options live in
`graphkir/typing_mulit_allele.py`.

`graphkir.main.main` reads a flat argparse namespace, so the config is projected
onto one. Anything the config does not speak to keeps the legacy CLI's own
default, which is why the two entry points agree wherever they overlap.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # `pipeline` imports this module's caller, so keep it lazy
    from .pipeline import GraphKir2RunConfig


def _typing_kwargs(config: "GraphKir2RunConfig") -> dict[str, object]:
    """The typing parameters that distinguish graphkir2 from its predecessor.

    `top_n` is included because the graphkir2 default is 5000, while the typer
    class defaults to 300 and the legacy CLI passes 600.
    """
    t = config.typing
    return {
        "top_n": t.top_n,
        "multi_map_mode": config.mapping.multi_map_policy,
        "mixture_likelihood": t.mixture_likelihood,
        "mixture_refine": t.mixture_refine,
        "outlier_prob": t.outlier_prob,
        "exon_candidate_threshold": t.exon_candidate_threshold,
        "exon_candidate_top_k": t.exon_candidate_top_k,
        "exon_weight": t.exon_weight,
        "select_min_fraction_ratio": t.select_min_fraction_ratio,
        "ambiguity_neutral_prob": t.ambiguity_neutral_prob,
        "margin_score_gap": t.margin_gap,
        "margin_score_scale": t.margin_scale,
    }
    # Not forwarded: the private-support / discard-fallback family and the
    # gene-keyed weight strings. Every one of them is empty or neutral by
    # default, and setting them on the command line has no effect.


def build_namespace(
    config: "GraphKir2RunConfig",
    r1: list[str] | None = None,
    r2: list[str] | None = None,
    cn_provided: list[str] | None = None,
    log_level: str = "INFO",
    plot: bool = False,
) -> argparse.Namespace:
    """Project the config onto the namespace `graphkir.main.main` consumes."""
    inputs = config.inputs
    return argparse.Namespace(
        thread=config.runtime.threads,
        engine=config.engine.name,
        log_level=log_level,
        plot=plot,
        r1=list(r1 or []),
        r2=list(r2 or []),
        input_csv=inputs.manifest_path or "",
        output_folder=inputs.output_folder or "",
        output_cohort_name=inputs.output_cohort_name,
        index_folder=config.index.index_folder,
        index_wgs=config.reference.wgs_index_path,
        ref_genome=config.reference.genome,
        ipd_version=config.index.ipd_version,
        msa_type=config.index.msa_type,
        msa_no_exon_only_allele=not config.index.use_exon_only_alleles,
        allele_strategy=config.typing.strategy,
        cn_provided=list(cn_provided or []),
        cn_cohort=config.copy_number.cohort_mode,
        cn_diploid_gene=config.copy_number.diploid_gene,
        cn_3dl3_not_diploid=not config.copy_number.assume_3dl3_diploid,
        cn_exon=False,
        cn_algorithm=config.copy_number.algorithm,
        cn_dist_dev=0.08,
        cn_select="p75",
        pop="",
        step_skip_extraction=inputs.skip_extraction,
        step_skip_typing=False,
        typing_kwargs=_typing_kwargs(config),
    )


def execute(
    config: "GraphKir2RunConfig",
    r1: list[str] | None = None,
    r2: list[str] | None = None,
    cn_provided: list[str] | None = None,
    log_level: str = "INFO",
    plot: bool = False,
) -> None:
    """Run the pipeline described by `config`.

    Imported lazily: `graphkir.main` pulls in plotly and the external-tool layer,
    which the plan-printing paths have no use for.
    """
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from graphkir.main import main as legacy_main

    legacy_main(
        build_namespace(
            config,
            r1=r1,
            r2=r2,
            cn_provided=cn_provided,
            log_level=log_level,
            plot=plot,
        )
    )

    if config.typing.report_novelty:
        _report_novelty(config)


def _report_novelty(config: "GraphKir2RunConfig") -> None:
    """Write `<cohort>.novel.tsv` beside the allele calls.

    A post-pass, not a pipeline stage: it reads the typing JSON and the allele
    table the run just produced and changes neither. Failing to produce the
    report must never fail a run that has already typed successfully, so
    anything short of a programming error is logged and swallowed.

    It is a separate file because the shapes differ -- `.allele.tsv` carries one
    row per sample with the alleles joined into one field, while novelty is a
    statement about each called copy.
    """
    from graphkir.utils import logger
    from graphkir2.typing.novelty import NoveltyModel, run

    cohort = config.inputs.output_cohort_name
    if not cohort:
        logger.info("[Novelty] no cohort prefix, skipped")
        return
    allele_tsv = cohort + ".allele.tsv"
    if not os.path.exists(allele_tsv):
        logger.info(f"[Novelty] {allele_tsv} not found, skipped")
        return

    search_dir = config.inputs.output_folder or os.path.dirname(allele_tsv) or "."
    output_tsv = cohort + ".novel.tsv"
    try:
        model = NoveltyModel.load()
        n = run(allele_tsv, search_dir, output_tsv, model=model,
                multi_map_mode=config.mapping.multi_map_policy)
    except Exception as exc:  # noqa: BLE001 - reporting must not break typing
        logger.error(f"[Novelty] report FAILED, typing output is unaffected: {exc}")
        return
    logger.info(f"[Novelty] {n} copies scored with model {model.version}"
                f" -> {output_tsv}")
