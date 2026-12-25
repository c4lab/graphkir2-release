"""CLI entrypoint for graphkir2.

The `--print-*` flags describe a run without performing it; with no such
flag the configuration is executed end to end.
"""

from __future__ import annotations

import argparse

from .benchmark.runner import BenchmarkLabel
from .config import (
    CopyNumberConfig,
    EngineConfig,
    GraphKir2RuntimeConfig,
    IndexConfig,
    InputConfig,
    MappingConfig,
    ReferenceConfig,
    TypingConfig,
)
from .core.execute import execute
from .core.pipeline import GraphKir2Pipeline, GraphKir2RunConfig
from .io.manifest import load_sample_manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the graphkir2 CLI parser."""
    parser = argparse.ArgumentParser(
        prog="graphkir2",
        description="KIR allele typing and copy-number estimation from short reads.",
    )
    parser.add_argument(
        "--print-plan",
        action="store_true",
        help="Print the pipeline plan instead of running it.",
    )
    parser.add_argument(
        "--benchmark-label",
        default="dev",
        help="Label used to distinguish benchmark runs.",
    )
    parser.add_argument(
        "--print-layout",
        action="store_true",
        help="Print the current graphkir2 module layout.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the current graphkir2 configuration snapshot.",
    )
    parser.add_argument(
        "--print-mapping-plan",
        action="store_true",
        help="Build and print the mapping plan derived from config + manifest.",
    )
    parser.add_argument(
        "--print-cn-plan",
        action="store_true",
        help="Build and print the copy-number plan derived from mapping + config.",
    )
    parser.add_argument(
        "--print-typing-plan",
        action="store_true",
        help="Build and print the typing plan derived from mapping + CN + config.",
    )
    parser.add_argument(
        "--print-benchmark-summary",
        action="store_true",
        help="Build and print an end-to-end benchmark planning summary.",
    )
    parser.add_argument(
        "--print-benchmark-json",
        action="store_true",
        help="Build and print an end-to-end benchmark summary as JSON.",
    )
    parser.add_argument(
        "--print-compare-summary",
        action="store_true",
        help="Print an old-vs-new comparison summary with the legacy command.",
    )
    parser.add_argument(
        "--print-compare-json",
        action="store_true",
        help="Print an old-vs-new comparison summary as JSON.",
    )
    parser.add_argument(
        "--input-csv",
        help="Path to a Graph-KIR style sample manifest CSV.",
    )
    parser.add_argument(
        "--print-manifest",
        action="store_true",
        help="Parse and print the sample manifest specified by --input-csv.",
    )
    parser.add_argument("--thread", type=int, default=2, help="Number of threads.")
    parser.add_argument(
        "--memory-gb", type=int, default=7, help="Memory budget hint in GB."
    )
    parser.add_argument(
        "--engine",
        default="local",
        choices=["local", "docker", "podman", "singularity"],
        help="Execution backend.",
    )
    parser.add_argument(
        "--ref-genome",
        default="hg19",
        choices=["hg19", "hg38"],
        help="Reference genome selection.",
    )
    parser.add_argument(
        "--index-folder", default="index", help="Index folder for Graph-KIR assets."
    )
    parser.add_argument(
        "--ipd-version", default="2100", help="IPD-KIR version label."
    )
    parser.add_argument(
        "--msa-type", default="ab_2dl1s1", help="MSA layout choice."
    )
    parser.add_argument(
        "--msa-no-exon-only-allele",
        action="store_true",
        help="Disable exon-only alleles when building the index model.",
    )
    parser.add_argument(
        "--multi-map-policy",
        default="likelihood",
        choices=["discard", "best-only", "weighted", "margin", "likelihood"],
        help="How graphkir2 should treat multi-mapped reads in the mapping stage.",
    )
    parser.add_argument(
        "--r1",
        nargs="+",
        default=[],
        help="Read-1 FASTQ file(s). Use --input-csv instead for a cohort.",
    )
    parser.add_argument(
        "--r2",
        nargs="+",
        default=[],
        help="Read-2 FASTQ file(s), in the same order as --r1.",
    )
    parser.add_argument(
        "--output-folder",
        default="",
        help="Directory for per-sample intermediates and results.",
    )
    parser.add_argument(
        "--cn-provided",
        nargs="+",
        default=[],
        help="Pre-computed per-sample copy-number TSVs, in --r1 order.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save and open the CN / mapping-statistics plots.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity for the run.",
    )
    parser.add_argument(
        "--allele-strategy",
        default="exonfirst",
        choices=["full", "exonfirst"],
        help=(
            "Allele typing strategy. 'exonfirst' decides the allele class on "
            "exonic variants and refines it with intronic ones (default). "
            "'full' scores every variant at once, reproducing the predecessor."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5000,
        help="Candidate genotypes kept per search round during typing.",
    )
    parser.add_argument(
        "--no-mixture-likelihood",
        action="store_true",
        help=(
            "Score a genotype by the best-matching copy per read instead of by "
            "the mixture over its copies. Reproduces the predecessor."
        ),
    )
    parser.add_argument(
        "--no-mixture-refine",
        action="store_true",
        help=(
            "Do not apply the mixture at the suballele refinement stage. "
            "Reproduces the predecessor's 7-digit behaviour."
        ),
    )
    parser.add_argument(
        "--no-novelty",
        action="store_true",
        help=(
            "Do not write <cohort>.novel.tsv. The report states, per called "
            "copy, whether the evidence says it departs from the IPD-KIR record "
            "it is named after; it never changes an allele call. Most copies "
            "come back 'unresolved', which is the honest answer for short reads."
        ),
    )
    parser.add_argument(
        "--outlier-prob",
        type=float,
        default=0.01,
        help=(
            "Probability that a read came from outside the gene's own copies, "
            "capping any single read's influence at log10(1/p). 0 disables it."
        ),
    )
    parser.add_argument(
        "--exon-candidate-threshold",
        type=float,
        default=0.95,
        help=(
            "Score fraction of the best exon-stage candidate that a class must "
            "reach to enter intron refinement (lower admits more)."
        ),
    )
    parser.add_argument(
        "--exon-candidate-top-k",
        type=int,
        default=1,
        help="Force at least K exon-stage candidates into intron refinement.",
    )
    parser.add_argument(
        "--allele-exon-weight",
        type=float,
        default=1.0,
        help="Extra likelihood weight applied to exon variants during typing.",
    )
    parser.add_argument(
        "--allele-gene-exon-weights",
        default="",
        help="Optional `GENE:WEIGHT,...` overrides for exon weighting.",
    )
    parser.add_argument(
        "--allele-margin-gap",
        type=float,
        default=5.0,
        help="Top1-top2 score gap threshold below which near-tie alignments share weight.",
    )
    parser.add_argument(
        "--allele-margin-scale",
        type=float,
        default=2.0,
        help="Softmax score scale used when graphkir2 keeps near-tie alignments in margin mode.",
    )
    parser.add_argument(
        "--allele-ambiguity-neutral-prob",
        type=float,
        default=0.999,
        help="Neutral allele probability used for non-target read mass in likelihood mode.",
    )
    parser.add_argument(
        "--allele-select-min-fraction-ratio",
        type=float,
        default=0.5,
        help="Minimum selected allele fraction as a ratio of expected 1/CN fraction.",
    )
    parser.add_argument(
        "--allele-base-top-n",
        type=int,
        default=0,
        help="Lower typing top-n for non-target genes; 0 keeps the global top-n.",
    )
    parser.add_argument(
        "--allele-gene-base-top-ns",
        default="",
        help="Comma-separated gene-specific non-target top-n overrides, e.g. `KIR2DL1:1000`.",
    )
    parser.add_argument(
        "--allele-cross-gene-neutralization-groups",
        default="",
        help="Comma-separated slash groups to neutralize in cross-gene ambiguous reads, e.g. `KIR2DS3/KIR2DS5`.",
    )
    parser.add_argument(
        "--allele-private-support-genes",
        default="",
        help="Comma-separated pure genes to rerank with private-variant support.",
    )
    parser.add_argument(
        "--allele-private-support-lambda",
        type=float,
        default=0.0,
        help="Weight for private-variant support reranking.",
    )
    parser.add_argument(
        "--allele-private-support-window",
        type=float,
        default=0.0,
        help="Only rerank candidates within this log-likelihood window.",
    )
    parser.add_argument(
        "--allele-private-support-condition-alleles",
        default="",
        help="Comma-separated allele prefixes required before private-support rescue, e.g. `KIR2DS3*00201`.",
    )
    parser.add_argument(
        "--allele-private-support-cross-gene-ratio",
        type=float,
        default=0.0,
        help="Minimum cross-gene share of selected-private positive support before rescue.",
    )
    parser.add_argument(
        "--allele-private-support-discard-fallback-genes",
        default="",
        help="Comma-separated genes allowed to fall back to discard-style typing after rescue.",
    )
    parser.add_argument(
        "--allele-private-support-discard-fallback-residual-alleles",
        default="",
        help="Allele prefixes that trigger discard fallback if still present after rescue.",
    )
    parser.add_argument(
        "--allele-private-support-discard-fallback-introduced-alleles",
        default="",
        help="Allele prefixes that trigger fallback if introduced by rescue.",
    )
    parser.add_argument(
        "--allele-private-support-discard-fallback-introduced-max-ratio",
        type=float,
        default=0.0,
        help="Maximum cross-gene ratio for introduced-allele discard fallback.",
    )
    parser.add_argument(
        "--allele-private-support-discard-fallback-max-score",
        type=float,
        default=0.0,
        help="Maximum base private-support score still allowed to trigger discard fallback.",
    )
    parser.add_argument(
        "--allele-private-support-discard-fallback-residual-min-ratio",
        type=float,
        default=0.0,
        help="Minimum cross-gene ratio for residual-allele discard fallback unless the base call has an introduced-risk allele.",
    )
    parser.add_argument(
        "--allele-functional-discard-fallback-genes",
        default="",
        help="Comma-separated genes allowed to use discard evidence for weak functional likelihood calls.",
    )
    parser.add_argument(
        "--allele-functional-discard-fallback-resolution",
        type=int,
        default=3,
        help="Allele field length used when comparing functional discard fallback calls.",
    )
    parser.add_argument(
        "--allele-functional-discard-fallback-max-score",
        type=float,
        default=0.0,
        help="Maximum selected-call private-support score allowed to trigger functional discard fallback.",
    )
    parser.add_argument(
        "--allele-functional-discard-fallback-min-score-delta",
        type=float,
        default=0.0,
        help="Minimum private-support score advantage required for functional discard fallback.",
    )
    parser.add_argument(
        "--allele-functional-discard-fallback-promoted-alleles",
        default="",
        help="Allele prefixes whose likelihood-only promotion may be guarded by discard functional evidence.",
    )
    parser.add_argument(
        "--allele-functional-discard-fallback-protected-alleles",
        default="",
        help="Discard allele prefixes to protect when a configured promoted allele replaces them.",
    )
    parser.add_argument(
        "--allele-highest-suffix-tie-break-genes",
        default="",
        help="Comma-separated genes where exact likelihood ties keep the highest 7-digit suffix within the same 5-digit call.",
    )
    parser.add_argument(
        "--cn-diploid-gene",
        default="",
        help="Diploid gene hint used by CN estimation.",
    )
    parser.add_argument(
        "--cn-cohort",
        action="store_true",
        help="Enable cohort-based CN estimation.",
    )
    parser.add_argument(
        "--cn-3dl3-not-diploid",
        action="store_true",
        help="Do not assume KIR3DL3 is diploid.",
    )
    parser.add_argument(
        "--cn-algorithm",
        default="LCND",
        choices=["LCND", "KDE"],
        help="CN model: LCND (default) or KDE.",
    )
    parser.add_argument(
        "--step-skip-extraction",
        action="store_true",
        help="Skip WGS extraction in the future pipeline.",
    )
    parser.add_argument(
        "--output-cohort-name",
        default="cohort",
        help="Cohort output prefix used when planning merged outputs.",
    )
    return parser


def build_config(args: argparse.Namespace) -> GraphKir2RunConfig:
    """Assemble the run configuration from parsed arguments.

    Split out of `entrypoint` so a test can assert what the shipped defaults
    actually are without running a pipeline.
    """
    return GraphKir2RunConfig(
        benchmark=BenchmarkLabel(name=args.benchmark_label),
        runtime=GraphKir2RuntimeConfig(
            threads=args.thread,
            memory_gb=args.memory_gb,
        ),
        engine=EngineConfig(name=args.engine),
        reference=ReferenceConfig(genome=args.ref_genome),
        index=IndexConfig(
            index_folder=args.index_folder,
            ipd_version=args.ipd_version,
            msa_type=args.msa_type,
            use_exon_only_alleles=not args.msa_no_exon_only_allele,
        ),
        inputs=InputConfig(
            manifest_path=args.input_csv or "",
            skip_extraction=args.step_skip_extraction,
            output_folder=args.output_folder,
            output_cohort_name=args.output_cohort_name,
        ),
        mapping=MappingConfig(multi_map_policy=args.multi_map_policy),
        copy_number=CopyNumberConfig(
            diploid_gene=args.cn_diploid_gene,
            cohort_mode=args.cn_cohort,
            assume_3dl3_diploid=not args.cn_3dl3_not_diploid,
            algorithm=args.cn_algorithm,
        ),
        typing=TypingConfig(
            strategy=args.allele_strategy,
            top_n=args.top_n,
            mixture_likelihood=not args.no_mixture_likelihood,
            mixture_refine=not args.no_mixture_refine,
            report_novelty=not args.no_novelty,
            outlier_prob=args.outlier_prob,
            exon_candidate_threshold=args.exon_candidate_threshold,
            exon_candidate_top_k=args.exon_candidate_top_k,
            exon_weight=args.allele_exon_weight,
            gene_exon_weights=args.allele_gene_exon_weights,
            margin_gap=args.allele_margin_gap,
            margin_scale=args.allele_margin_scale,
            ambiguity_neutral_prob=args.allele_ambiguity_neutral_prob,
            select_min_fraction_ratio=args.allele_select_min_fraction_ratio,
            base_top_n=args.allele_base_top_n,
            gene_base_top_ns=args.allele_gene_base_top_ns,
            cross_gene_neutralization_groups=args.allele_cross_gene_neutralization_groups,
            private_support_genes=args.allele_private_support_genes,
            private_support_lambda=args.allele_private_support_lambda,
            private_support_window=args.allele_private_support_window,
            private_support_condition_alleles=args.allele_private_support_condition_alleles,
            private_support_cross_gene_ratio=args.allele_private_support_cross_gene_ratio,
            private_support_discard_fallback_genes=args.allele_private_support_discard_fallback_genes,
            private_support_discard_fallback_residual_alleles=args.allele_private_support_discard_fallback_residual_alleles,
            private_support_discard_fallback_introduced_alleles=args.allele_private_support_discard_fallback_introduced_alleles,
            private_support_discard_fallback_introduced_max_ratio=args.allele_private_support_discard_fallback_introduced_max_ratio,
            private_support_discard_fallback_max_score=args.allele_private_support_discard_fallback_max_score,
            private_support_discard_fallback_residual_min_ratio=args.allele_private_support_discard_fallback_residual_min_ratio,
            functional_discard_fallback_genes=args.allele_functional_discard_fallback_genes,
            functional_discard_fallback_resolution=args.allele_functional_discard_fallback_resolution,
            functional_discard_fallback_max_score=args.allele_functional_discard_fallback_max_score,
            functional_discard_fallback_min_score_delta=args.allele_functional_discard_fallback_min_score_delta,
            functional_discard_fallback_promoted_alleles=args.allele_functional_discard_fallback_promoted_alleles,
            functional_discard_fallback_protected_alleles=args.allele_functional_discard_fallback_protected_alleles,
            highest_suffix_tie_break_genes=args.allele_highest_suffix_tie_break_genes,
        ),
        print_plan=args.print_plan,
        print_layout=args.print_layout,
        print_config=args.print_config,
    )


def entrypoint() -> None:
    """Run the graphkir2 CLI."""
    args = build_parser().parse_args()
    config = build_config(args)
    pipeline = GraphKir2Pipeline(config)
    if args.print_manifest:
        if not args.input_csv:
            raise SystemExit("--print-manifest requires --input-csv")
        manifest = load_sample_manifest(args.input_csv)
        print(manifest.describe())
        return
    if args.print_plan:
        print(pipeline.describe())
        return
    if args.print_layout:
        print(pipeline.describe_layout())
        return
    if args.print_config:
        print(pipeline.describe_config())
        return
    if args.print_mapping_plan:
        print(pipeline.describe_mapping_plan())
        return
    if args.print_cn_plan:
        print(pipeline.describe_copy_number_plan())
        return
    if args.print_typing_plan:
        print(pipeline.describe_typing_plan())
        return
    if args.print_benchmark_summary:
        print(pipeline.describe_benchmark_summary())
        return
    if args.print_benchmark_json:
        print(pipeline.benchmark_summary_json())
        return
    if args.print_compare_summary:
        print(pipeline.describe_comparison_summary())
        return
    if args.print_compare_json:
        print(pipeline.comparison_summary_json())
        return
    if not args.input_csv and not args.r1:
        raise SystemExit(
            "nothing to run: give --r1/--r2 for one sample or --input-csv for a "
            "cohort. Use --print-plan to inspect a configuration without running."
        )
    execute(
        config,
        r1=args.r1,
        r2=args.r2,
        cn_provided=args.cn_provided,
        log_level=args.log_level,
        plot=args.plot,
    )
