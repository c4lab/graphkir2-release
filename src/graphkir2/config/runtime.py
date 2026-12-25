"""Runtime configuration primitives for graphkir2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphKir2RuntimeConfig:
    """Resource and execution defaults for graphkir2."""

    threads: int = 2
    memory_gb: int = 7


@dataclass(frozen=True)
class EngineConfig:
    """Execution backend configuration."""

    name: str = "local"


@dataclass(frozen=True)
class ReferenceConfig:
    """Reference-genome selection for WGS extraction and related tasks."""

    genome: str = "hg19"
    # Mirrors legacy graphkir's --index-wgs: an explicit path to an already
    # BWA-indexed reference, used instead of the conventional
    # `{index_folder}/hs37d5.fa.gz` / `hs38noalt.fa.gz`. Artifact names are
    # derived from this path, so it has to be recorded to address the outputs
    # of a run that used it.
    wgs_index_path: str = ""


@dataclass(frozen=True)
class IndexConfig:
    """Index and database configuration for graphkir2."""

    index_folder: str = "index"
    ipd_version: str = "2100"
    msa_type: str = "ab_2dl1s1"
    use_exon_only_alleles: bool = True


@dataclass(frozen=True)
class InputConfig:
    """Input-side configuration."""

    manifest_path: str = ""
    skip_extraction: bool = False
    output_folder: str = ""
    output_cohort_name: str = ""


@dataclass(frozen=True)
class MappingConfig:
    """Mapping-stage configuration."""

    # Keep ambiguous alignments and let the typing likelihood weigh them.
    # The legacy CLI discards multi-mapped reads instead ("discard").
    multi_map_policy: str = "likelihood"


@dataclass(frozen=True)
class TypingConfig:
    """Allele-typing configuration."""

    # Decide the allele class on exon variants, then refine it with introns, and
    # score a genotype as a mixture over its copies.
    strategy: str = "exonfirst"
    mixture_likelihood: bool = True
    # Use the mixture in the refinement stage too. Under the max score a
    # homozygous suballele pair structurally cannot win.
    mixture_refine: bool = True
    # How many exon-stage candidates reach intron refinement (lower admits more).
    exon_candidate_threshold: float = 0.95
    # Always refine at least this many top exon candidates, whatever the threshold
    # admits. The threshold is multiplicative on a log-likelihood, so its band
    # narrows as read depth falls.
    exon_candidate_top_k: int = 1
    # Fraction of reads assumed not to come from this gene at all -- cross-
    # mapped from a paralogue, contaminated, or unplaceable. Caps how much one
    # read can separate two genotypes at log10(1/outlier_prob); 0 disables it.
    outlier_prob: float = 0.01
    # How many candidate genotypes survive each round of the search. The legacy
    # CLI uses 600.
    top_n: int = 5000
    # Emit `<cohort>.novel.tsv`: for each called copy, a score for how far the
    # read evidence departs from the IPD-KIR record it is named after, and one of
    # candidate_novel / known / unresolved. The caller can only name alleles that
    # are in its index. This is reporting only: it does not change an allele call.
    report_novelty: bool = True
    exon_weight: float = 1.0
    gene_exon_weights: str = ""
    margin_gap: float = 5.0
    margin_scale: float = 2.0
    ambiguity_neutral_prob: float = 0.999
    select_min_fraction_ratio: float = 0.5
    base_top_n: int = 0
    gene_base_top_ns: str = ""
    cross_gene_neutralization_groups: str = ""
    private_support_genes: str = ""
    private_support_lambda: float = 0.0
    private_support_window: float = 0.0
    private_support_condition_alleles: str = ""
    private_support_cross_gene_ratio: float = 0.0
    private_support_discard_fallback_genes: str = ""
    private_support_discard_fallback_residual_alleles: str = ""
    private_support_discard_fallback_introduced_alleles: str = ""
    private_support_discard_fallback_introduced_max_ratio: float = 0.0
    private_support_discard_fallback_max_score: float = 0.0
    private_support_discard_fallback_residual_min_ratio: float = 0.0
    functional_discard_fallback_genes: str = ""
    functional_discard_fallback_resolution: int = 3
    functional_discard_fallback_max_score: float = 0.0
    functional_discard_fallback_min_score_delta: float = 0.0
    functional_discard_fallback_promoted_alleles: str = ""
    functional_discard_fallback_protected_alleles: str = ""
    highest_suffix_tie_break_genes: str = ""


@dataclass(frozen=True)
class CopyNumberConfig:
    """Copy-number estimation configuration."""

    diploid_gene: str = ""
    cohort_mode: bool = False
    assume_3dl3_diploid: bool = True
    # LCND is the method of the Graph-KIR paper and the legacy CLI's default. KDE
    # on a single sample whose backbones share one depth cluster can call every
    # gene CN=1.
    algorithm: str = "LCND"
