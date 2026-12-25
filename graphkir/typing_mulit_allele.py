"""
Our main typing method
"""
from __future__ import annotations
import io
import copy
from typing import Optional, Iterable
from itertools import chain, product
from collections import defaultdict, Counter
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import plotly.express as px
import plotly.graph_objects as go

from .utils import logger, limitAlleleField
from .msa2hisat import Variant
from .hisat2 import PairRead


FloatNdArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int_]
BoolArray = npt.NDArray[np.bool_]


def _logSumExp10(values: FloatNdArray) -> float:
    """log10(sum(10**values)) without leaving float range."""
    if not len(values):
        return -np.inf
    peak = float(np.max(values))
    if not np.isfinite(peak):
        return peak
    return peak + float(np.log10(np.sum(np.power(10.0, values - peak))))


def _pair_read_name(read: PairRead) -> str:
    """Extract the physical read-pair name from a PairRead."""
    if read.l_sam:
        return read.l_sam.split("\t", 1)[0]
    if read.r_sam:
        return read.r_sam.split("\t", 1)[0]
    return ""


@dataclass
class TypingResult:
    """
    Our typing result of each CN step

    Attributes:
      n: CN
      value:       The log-likelihood of the top-n allele set
      allele_id:   The id in top-n allele set
      allele_name: The allele names in top-n allele set
      allele_prob: The probility of the top-n allele set for each read
      fraction:    The perpotion of reads belonging to the allele in allele set
      value_sum_indv: The value of each allele at CN=1
      allele_name_group:
          The group of alleles that belongs to each allele in allele_name(s)
          e.g.
          ```
          allele_name = [00201, 00101]
          allele_name_group = [[0020101, 0020102], [00106, 0010103]]
          ```
    """

    n: int
    value: FloatNdArray             # size: top_n
    value_sum_indv: FloatNdArray    # size: top_n x n
    allele_id: IdArray              # size: top_n x n
    allele_name: list[list[str]]    # size: top_n x n
    allele_prob: FloatNdArray       # size: read x top_n
    fraction: FloatNdArray          # size: top_n x n
    fraction_uniq: FloatNdArray     # size: top_n x n
    allele_name_group: list[list[list[str]]] = field(default_factory=list)
                                    # size: top_n x n x group_size

    def isFail(self) -> bool:
        return not len(self.value)

    def selectBest(
        self,
        filter_fraction: bool = True,
        filter_minor: bool = False,
        min_fraction_ratio: float = 0.5,
    ) -> list[str]:
        """
        Select the best allele set by the maximum of likelihood
        whlie considering abundance (fraction).

        The criteria is that the allele set will be ignore
        if one the allele has abundance small than 0.5 / CN.

        If all allele set cannot meet the criteria, return first result.

        Example:
          loss -1  fraction 0.1 0.9
          loss -2  fraction 0.05 0.95
          loss -3  fraction 0.2 0.8
          loss -4  fraction 0.4 0.6  -> OK
        """
        ids: Iterable[int] = range(len(self.fraction))
        if filter_fraction:
            expect_prob = 1 / self.n
            ids = filter(
                lambda i: all(i >= expect_prob * min_fraction_ratio for i in self.fraction[i]),
                ids
            )
        if filter_minor:
            ids = filter(
                lambda i: np.abs(self.value_sum_indv[i]).min()
                        / np.abs(self.value_sum_indv[i]).max() > 0.8,
                ids
            )
            # ids = filter(lambda i: np.abs(self.fraction_uniq[i]).min() / np.abs(self.fraction_uniq[i]).max() > 0.1, ids)
        ids = list(ids) or [0]
        best_id = ids[0]

        if not self.isFail():
            logger.debug(f"[Allele] Select best rank: {best_id}")
            assert len(self.allele_name[best_id]) == self.n
            return self.allele_name[best_id]
        logger.warning(f"[Allele] No candidates found. Return fail")
        return ["fail"] * self.n

    def selectByMarginal(
        self,
        resolutions: tuple[int, ...] = (3, 5, 7),
        min_fraction_ratio: float = 0.5,
    ) -> list[str]:
        """
        Choose the genotype by marginal likelihood at each reported resolution.

        `selectBest` returns the single highest-scoring full-resolution
        genotype and lets the report truncate it, so a 3-digit answer is decided
        by whichever *suballele* pair happened to peak. The quantity that
        actually matters for a 3-digit answer is the total likelihood of the
        3-digit class, summed over every suballele combination inside it: a
        class made of many individually-mediocre pairs can be better supported
        than a class that owns one sharp peak. This walks the resolutions
        outside-in, keeping the best-supported class at each level, which is the
        Bayes choice at every resolution.
        """
        if self.isFail():
            return ["fail"] * self.n

        expect_prob = 1 / self.n
        allowed = [
            i
            for i in range(len(self.fraction))
            if all(f >= expect_prob * min_fraction_ratio for f in self.fraction[i])
        ] or list(range(len(self.value)))

        for resolution in resolutions:
            groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
            for i in allowed:
                key = tuple(
                    sorted(
                        limitAlleleField(name, resolution)
                        for name in self.allele_name[i]
                    )
                )
                groups[key].append(i)
            if len(groups) <= 1:
                continue
            best_key = max(
                groups, key=lambda k: _logSumExp10(self.value[groups[k]])
            )
            allowed = groups[best_key]

        # `allowed` keeps the pool's descending-score order
        return self.allele_name[allowed[0]]

    def identifiabilityMargins(
        self, selected_index: int, resolution: int
    ) -> list[float]:
        """
        Per-copy evidence that the call is pinned down at `resolution` digits.

        For each copy of the selected genotype, find the best-scoring ranked
        alternative whose multiset of `resolution`-digit classes differs from
        the selected one *at that copy*, and report how much likelihood is given
        up by switching to it. A large margin means the reads genuinely
        distinguish this class; a margin near zero means the ranking picked one
        of several equally-supported classes and the specific answer is not
        supported by the data, only by tie-breaking order.

        Returns +inf for a copy that has no such alternative in the pool.
        """
        selected = self.allele_name[selected_index]
        selected_classes = [limitAlleleField(name, resolution) for name in selected]
        best_value = self.value[selected_index]
        margins: list[float] = []
        for copy_i, own_class in enumerate(selected_classes):
            others = Counter(selected_classes)
            others[own_class] -= 1
            margin = float("inf")
            for cand_i, cand_names in enumerate(self.allele_name):
                if cand_i == selected_index:
                    continue
                cand_classes = Counter(
                    limitAlleleField(name, resolution) for name in cand_names
                )
                # keep the rest of the genotype, change this copy's class
                if cand_classes[own_class] > others[own_class]:
                    continue
                margin = float(best_value - self.value[cand_i])
                break  # ranked by score, so the first hit is the closest rival
            margins.append(margin)
        return margins

    def print(self, num: int = 100, top_threshold: float = 0.9) -> None:
        """
        Print the first `num` typing result

        Example:
            ```
            2
            0 -52.37587690948907
              id   1 name KIR3DS1*0130108      fraction 0.35294
              id   2 name KIR3DS1*078          fraction 0.64705
            1 -52.37587690948907
              id   0 name KIR3DS1*0130107      fraction 0.42156
              id   2 name KIR3DS1*078          fraction 0.57843
            ```
        """
        # out = sys.stdout
        out = io.StringIO()
        print("Allele_num = ", self.n, file=out)

        if self.isFail():
            print("Fail Alleles:", ["fail"] * self.n)
            return

        ranks = self.topRank(top_threshold)
        print_n = 0
        for rank in ranks:
            if print_n > num:
                break
            print_n += 1
            print("Rank",      rank,
                  "probility", self.value[rank],
                  "sum",       self.value_sum_indv[rank].sum(), file=out)

            assert self.n == self.allele_id.shape[1]
            for i in range(self.n):
                print("  id",       f"{self.allele_id     [rank][i]:3}",    end=" ", file=out)
                print("  name",     f"{self.allele_name   [rank][i]:20s}",  end=" ", file=out)
                print("  fraction", f"{self.fraction      [rank][i]:.5f}",  end=" ", file=out)
                print("  sum",      f"{self.value_sum_indv[rank][i]:8.3f}", end=" ", file=out)
                # print("  uniq",     f"{self.fraction_uniq[rank][i] :8.5f}", end=" ")
                if self.allele_name_group:
                    print("  group", f"{self.allele_name_group[rank][i]}", end=" ", file=out)
                print(file=out)
        logger.debug(f"[Allele] {out.getvalue()}")

    def setNameGroup(self, allele_group_mapping: dict[str, list[str]]) -> None:
        """extend the allele groups by allele_name and save in allele_name_group"""
        self.allele_name_group = [
            [allele_group_mapping[j] for j in i] for i in self.allele_name
        ]

    def sortByScoreAndEveness(self, preserve_topn: int = -1) -> TypingResult:
        """reorder the internal top_n axis by score"""
        if preserve_topn == -1:
            preserve_topn = self.value.shape[0]

        rank_index = rankScore(self.value, self.value_sum_indv, self.fraction)
        return TypingResult(
            n              = self.n,
            value          = self.value                   [rank_index][:preserve_topn],
            value_sum_indv = self.value_sum_indv          [rank_index][:preserve_topn],
            allele_id      = self.allele_id               [rank_index][:preserve_topn],
            allele_name    = [self.allele_name[i] for i in rank_index][:preserve_topn],
            allele_prob    = self.allele_prob          [:, rank_index][:, :preserve_topn],
            fraction       = self.fraction                [rank_index][:preserve_topn],
            fraction_uniq  = self.fraction_uniq           [rank_index][:preserve_topn],
        )

    def topRank(self, threshold: float = 0.9) -> Iterable[int]:
        """
        Find the rank that likelihood value > max_likelihood * threshold

        Assume rank is sorted
        """
        assert not self.isFail()
        yield 0
        max_value = self.value[0]
        for i, v in enumerate(self.value):
            if i and v * threshold >= max_value:
                yield i

    def selectAllPossible(self, threshold: float = 0.9) -> list[tuple[float, list[str]]]:
        """Select all possible sets"""
        if self.isFail():
            return []
        ranks = self.topRank(threshold)
        groups_alleles = []
        for rank in ranks:
            groups_alleles.append((self.value[rank], self.allele_name[rank]))
        return groups_alleles


def argSortRow(data: FloatNdArray) -> list[int]:
    """Argsort the data by row"""
    return sorted(range(len(data)), key=lambda i: tuple(data[i]))


def rankScore(
    value: FloatNdArray, value_sum_indv: FloatNdArray, fraction: FloatNdArray
) -> list[int]:
    """
    Sort by likelihood score, sum of likelihood score per alele,
    and difference of allele abundance (smaller -> evenly-distributed)
    """
    fraction_diff = fraction - fraction.mean(axis=1, keepdims=True)           # size: top_n x CN
    fraction_diff = np.abs(fraction_diff).sum(axis=1)                         # size: top_n
    rank_index    = argSortRow(np.array([-value,
                                         -value_sum_indv.sum(axis=1),
                                         fraction_diff]).T)
    return rank_index                                                         # size: top_n


class AlleleTyping:
    """
    Our proposed method: Allele typing for multiple alleles

    Attributes:
      top_n (int): Consider top-n maximum likelihood to reduce computation
      results (list[TypingResult]): The typing result per steps
      probs (np.ndarray): The probility of read belong to the allele/allele-set
      log_probs (np.ndarray): log10 of probs
      id_to_allele (dict[int, str]): map the allele id to allele name
    """

    def __init__(
        self,
        reads: list[PairRead],
        variants: list[Variant],
        force_homo: bool | None = None,
        top_n: int = 300,
        no_empty: bool = True,
        variant_correction: bool = True,
        exon_weight: float = 1.0,
        ambiguity_likelihood: bool = False,
        ambiguity_neutral_prob: float = 0.999,
        ambiguity_target_weight_power: float = 1.0,
        mixture_likelihood: bool = False,
        distinct_allele_penalty: float = 0.0,
        exclude_exon_only_alleles: bool = False,
        exon_only_unknown_prob: float | None = None,
        mismatch_prob: float = 0.001,
        negative_mismatch_prob: float | None = None,
        divergence_penalty: float = 0.0,
        class_size_penalty: float = 0.0,
        class_size_resolution: int = 3,
        mixture_genotype_limit: int = 200000,
        outlier_prob: float = 0.0,
    ):
        """
        Parameters:
          reads: The reads belonged to the gene
          variants:
            The variants list.
            The variant_id in each reads will map to the variant for
            getting related alleles.
          mixture_likelihood:
            Rank the final CN-allele genotypes with an equal-weight mixture
            likelihood instead of the max-combination score. See typingMixture.
          distinct_allele_penalty:
            Log-likelihood charged per *extra distinct* allele in a genotype
            (0 disables). Only meaningful with mixture_likelihood, which is what
            puts genotypes of differing distinctness on one scale. See
            scoreGenotypes.
          exclude_exon_only_alleles:
            Drop exon-only IPD-KIR records (the "e"-suffixed alleles added by
            the index's add_exon_only_sequences step) from the *candidate* set.
            They keep contributing their variants to the read likelihoods, they
            just stop being selectable. See buildCandidateIndex.
          exon_only_unknown_prob:
            Probability assigned to an exon-only record at a *non-exon* variant,
            where it has no sequence and so no evidence either way (None keeps
            the original "treat as not carrying" behaviour). See onehot2Prob.
          mismatch_prob:
            Probability that an allele disagreeing with the observation at a
            variant position still produced the read. The 0.001 default is a
            pure Q30 base-error rate, which charges 3 log10 per disagreeing
            position and lets a handful of artefacts (graph-mapping noise,
            paralogous reads, database gaps) outweigh real signal; the true
            rate of "this position disagrees for a reason other than the allele
            being wrong" is higher. Raising it flattens that cliff.
          negative_mismatch_prob:
            Separate mismatch probability for *negative* observations (a variant
            the allele carries that the read does not show). None reuses
            mismatch_prob. See onehot2Prob.
          divergence_penalty:
            Log-likelihood charged per copy for how far an allele sits from its
            gene's typical divergence (its carried-variant count over the gene
            median). A flat prior over alleles is not neutral: an allele that
            carries more variants is a more flexible hypothesis and covers more
            of the spurious observations that error and cross-mapping produce.
            See
            scoreGenotypes.
          class_size_penalty / class_size_resolution:
            Correct the max-of-k bias between allele classes. Reporting works at
            `class_size_resolution` digits, but the score is the best *suballele*
            genotype, so a class holding ten suballeles gets ten chances at a
            high score while a class holding one gets one. Charging
            `penalty * log10(class members)` per copy is the usual correction.
          mixture_genotype_limit:
            Largest genotype space typingMixture will score exhaustively rather
            than fall back to the greedy search (0 always uses greedy). See
            exhaustiveGenotypes.
          outlier_prob:
            Probability that a read did not come from either copy of this gene
            at all -- cross-mapped from a paralogue, contaminated, or too
            error-laden to place. The likelihood currently assumes every read
            originates from the genotype, so one misplaced read casts a vote far
            larger than its information content. See mixtureLogProb.
            0 disables (bit-identical to before).
        """
        self.top_n = top_n
        self._no_empty = no_empty
        self.force_homo: bool | None = force_homo
        self.exon_weight = exon_weight
        self.ambiguity_likelihood = ambiguity_likelihood
        self.ambiguity_neutral_prob = ambiguity_neutral_prob
        self.ambiguity_target_weight_power = ambiguity_target_weight_power
        self.mixture_likelihood = mixture_likelihood
        self.distinct_allele_penalty = distinct_allele_penalty
        self.exclude_exon_only_alleles = exclude_exon_only_alleles
        self.exon_only_unknown_prob = exon_only_unknown_prob
        self.mismatch_prob = mismatch_prob
        self.negative_mismatch_prob = negative_mismatch_prob
        self.divergence_penalty = divergence_penalty
        self.class_size_penalty = class_size_penalty
        self.class_size_resolution = class_size_resolution
        self.mixture_genotype_limit = mixture_genotype_limit
        self.outlier_prob = outlier_prob
        self._exon_only_mask: BoolArray | None = None
        allele_names = self.collectAlleleNames(variants)

        # create variant_id -> variant
        # create array index -> allele name
        self.variants: dict[str, Variant] = {str(v.id): v for v in variants}
        self.id_to_allele: dict[int, str] = dict(enumerate(sorted(allele_names)))
        self.allele_to_id: dict[str, int] = {j: i for i, j in self.id_to_allele.items()}
        if self.exon_only_unknown_prob is not None:
            # needed by onehot2Prob, which runs inside the probs build below
            self._exon_only_mask = np.array(
                [
                    self.isExonOnlyAllele(self.id_to_allele[i])
                    for i in range(len(self.id_to_allele))
                ],
                dtype=bool,
            )

        if variant_correction:  # var_errcorr
            reads = self.errorCorrection(reads)
        if self._no_empty:  # reserve read position
            reads = self.removeEmptyReads(reads)
        self.reads = reads
        self.probs, self.read_weights = self.reads2AlleleProbAndWeights(reads)
        self.log_probs = np.log10(self.probs)
        self.weighted_log_probs = self.log_probs * self.read_weights[:, None] if self.log_probs.size else self.log_probs
        self.candidate_index = self.buildCandidateIndex()
        self.allele_divergence = self.buildAlleleDivergence(variants)
        self.allele_class_size = self.buildAlleleClassSize()

        self.result: list[TypingResult] = []
        # , allele_length: dict[str, float]):
        # allele_length = np.array([allele_length_map[self.allele_name_map_rev[i]]
        # for i in range(len(self.allele_name_map_rev))])
        # self.allele_length = allele_length / 10000.  # just a non-important normalize

    def getReadsNum(self) -> int:
        return len(self.probs)

    @staticmethod
    def isExonOnlyAllele(name: str) -> bool:
        """
        Exon-only IPD-KIR records are named with a trailing "e".

        These are alleles the database only has exon sequence for; the index
        adds them via `add_exon_only_sequences`. They therefore have far fewer
        defined variant positions than a full-length allele.
        """
        return name.endswith("e")

    def buildAlleleDivergence(self, variants: list[Variant]) -> FloatNdArray:
        """
        Each allele's carried-variant count over the gene's median count.

        1.0 is an ordinary allele for this gene; 2.0 carries twice as many
        variants as usual and can therefore agree with twice as many stray
        observations by luck.
        """
        size = len(self.allele_to_id)
        counts = np.zeros(size, dtype=float)
        for variant in variants:
            for allele in variant.allele:
                index = self.allele_to_id.get(allele)
                if index is not None:
                    counts[index] += 1.0
        present = counts[counts > 0]
        if not present.size:
            return np.zeros(size, dtype=float)
        return counts / float(np.median(present))

    def buildAlleleClassSize(self) -> FloatNdArray:
        """log10 of how many selectable suballeles share each allele's class."""
        size = len(self.allele_to_id)
        result = np.zeros(size, dtype=float)
        if not self.class_size_penalty:
            return result
        members: dict[str, int] = defaultdict(int)
        selectable = set(self.candidate_index.tolist())
        for index, name in self.id_to_allele.items():
            if index in selectable:
                members[limitAlleleField(name, self.class_size_resolution)] += 1
        for index, name in self.id_to_allele.items():
            count = members.get(limitAlleleField(name, self.class_size_resolution), 1)
            result[index] = np.log10(max(count, 1))
        return result

    def buildCandidateIndex(self) -> IdArray:
        """
        Allele ids that may be *selected* as part of a genotype.

        Excluding the exon-only records is not a coverage trade-off, it removes
        a scoring bias. `onehot2Prob` scores an allele as "does not carry this
        variant" wherever the allele is simply absent from `variant.allele`, so
        a record with no data outside the exons is never contradicted there and
        collects likelihood it has not earned. Their variants still shape the
        read likelihoods, they just stop being answers.
        """
        all_ids = np.arange(self.log_probs.shape[1] if self.log_probs.size else 0)
        if not self.exclude_exon_only_alleles or not all_ids.size:
            return all_ids
        keep = np.array(
            [not self.isExonOnlyAllele(self.id_to_allele[i]) for i in all_ids],
            dtype=bool,
        )
        if not keep.any():  # every allele of this gene is exon-only
            return all_ids
        return all_ids[keep]

    @staticmethod
    def removeEmptyReads(reads: list[PairRead]) -> list[PairRead]:
        """
        If the reads don't contains any information,
        i.e. no positive/negative variants in the read,
        discard it
        """
        return [read for read in reads if read.lpv + read.lnv + read.rpv + read.rnv]

    @staticmethod
    def collectAlleleNames(variants: list[Variant]) -> set[str]:
        return set(chain.from_iterable(map(lambda i: i.allele, variants)))

    def read2Onehot(self, variant: Variant) -> BoolArray:
        """Convert allele names in the variant into onehot encoding"""
        onehot: BoolArray = np.zeros(len(self.allele_to_id), dtype=bool)
        for allele in variant.allele:
            onehot[self.allele_to_id[allele]] = True
        return onehot

    def onehot2Prob(
        self,
        onehot: BoolArray,
        variant: Variant | None = None,
        negative: bool = False,
    ) -> FloatNdArray:
        """Onehot encoding -> probility"""
        # TODO: use quality
        mismatch = self.mismatch_prob
        if negative and self.negative_mismatch_prob is not None:
            # Positive and negative observations are not equally informative.
            # "the read carries this variant and the allele has it" is direct
            # evidence; "the read does not show a variant the allele carries"
            # also happens through dropout, uneven coverage and mapping, and
            # charging it the same rate systematically punishes the alleles that
            # carry the most variants.
            mismatch = self.negative_mismatch_prob
        prob = np.ones(onehot.shape) * mismatch
        prob[onehot] = 1.0 - mismatch
        if (
            self.exon_only_unknown_prob is not None
            and variant is not None
            and not variant.in_exon
            and self._exon_only_mask is not None
        ):
            # An exon-only record has no sequence outside the exons, so it is
            # not listed on any intron variant -- which the encoding above
            # cannot distinguish from "this allele is known not to carry it".
            # Every intronic observation therefore hands it unearned
            # likelihood. Score those positions as uninformative instead.
            prob[self._exon_only_mask] = self.exon_only_unknown_prob
        if variant is not None and variant.in_exon and self.exon_weight != 1.0:
            prob = np.power(prob, 1.0 / self.exon_weight)
        return prob

    def errorCorrection(self, reads: list[PairRead]) -> list[PairRead]:
        """Ignore low read-depth variant or very minor variant"""
        v_count: dict[tuple[str, bool], int] = defaultdict(int)
        for read in reads:
            for i in read.lpv + read.rpv:
                v_count[(i, True )] += 1
                v_count[(i, False)] += 0
            for i in read.lnv + read.rnv:
                v_count[(i, True )] += 0
                v_count[(i, False)] += 1

        exclude_v_pos = set()
        exclude_v_neg = set()
        for (vid, pn), num in v_count.items():
            if num + v_count[(vid, not pn)] < 3:  # min-depth
                exclude_v_pos.add(vid)
                exclude_v_neg.add(vid)
            elif (
                num / (num + v_count[(vid, not pn)]) < 0.2
            ):  # very small amount of variant
                if pn:
                    exclude_v_pos.add(vid)
                else:
                    exclude_v_neg.add(vid)

        # print("Exclude pos")
        # for i in exclude_v_pos:
        #     print(i, v[(i, True)], v[(i, False)])
        # print("Exclude neg")
        # for i in exclude_v_neg:
        #     print(i, v[(i, True)], v[(i, False)])
        for read in reads:
            read.lpv = [vid for vid in read.lpv if not vid in exclude_v_pos]
            read.rpv = [vid for vid in read.rpv if not vid in exclude_v_pos]
            read.lnv = [vid for vid in read.lnv if not vid in exclude_v_neg]
            read.rnv = [vid for vid in read.rnv if not vid in exclude_v_neg]
        return reads

    def read2AlleleProb(self, read: PairRead) -> FloatNdArray | None:
        """Position/Negative variants in one read -> allele probability vector."""
        prob_mod: list[FloatNdArray] = []
        prob = [
            *[
                self.onehot2Prob(self.read2Onehot(self.variants[i]), self.variants[i])
                for i in read.lpv
            ],
            *[
                self.onehot2Prob(self.read2Onehot(self.variants[i]), self.variants[i])
                for i in read.rpv
            ],
            *[
                self.onehot2Prob(
                    np.logical_not(self.read2Onehot(self.variants[i])),
                    self.variants[i],
                    negative=True,
                )
                for i in read.lnv
            ],
            *[
                self.onehot2Prob(
                    np.logical_not(self.read2Onehot(self.variants[i])),
                    self.variants[i],
                    negative=True,
                )
                for i in read.rnv
            ],
        ]
        for p in prob_mod:
            prob.append(p)

        if not prob:
            if not self._no_empty:
                prob = [np.ones(len(self.allele_to_id)) * 0.999]
            else:
                return None
        return np.stack(prob).prod(axis=0)

    def reads2AlleleProbAndWeights(
        self,
        reads: list[PairRead],
    ) -> tuple[FloatNdArray, FloatNdArray]:
        """Convert reads to allele probabilities and likelihood row weights."""
        if self.ambiguity_likelihood:
            return self.reads2AmbiguousAlleleProbAndWeights(reads)

        probs = []
        weights = []
        for read in reads:
            prob = self.read2AlleleProb(read)
            if prob is None:
                continue
            probs.append(prob)
            weights.append(read.weight)
        # probs = [i for i in probs if i is not None]
        if probs:
            return np.stack(probs), np.array(weights, dtype=float)
        else:
            logger.warning("[Allele] Error: Empty reads for typing (or Maybe read depth is too low)")
            return np.array([]), np.array([], dtype=float)

    def reads2AmbiguousAlleleProbAndWeights(
        self,
        reads: list[PairRead],
    ) -> tuple[FloatNdArray, FloatNdArray]:
        """
        Collapse alignments from the same physical read into a mixture likelihood.

        For a target gene, the alignment weights represent the probability that
        the physical read belongs to this gene. Any remaining mass is treated as
        neutral with respect to alleles of the current gene.
        """
        grouped_reads: dict[str, list[PairRead]] = defaultdict(list)
        for read in reads:
            grouped_reads[_pair_read_name(read)].append(read)

        probs = []
        for group in grouped_reads.values():
            group_probs: list[FloatNdArray] = []
            group_weights: list[float] = []
            for read in group:
                prob = self.read2AlleleProb(read)
                if prob is None:
                    continue
                group_probs.append(prob)
                group_weights.append(read.weight ** self.ambiguity_target_weight_power)
            if not group_probs:
                continue

            total_target_weight = min(sum(group_weights), 1.0)
            mixture = np.zeros(len(self.allele_to_id), dtype=float)
            for prob, weight in zip(group_probs, group_weights):
                mixture += prob * weight
            neutral_weight = max(0.0, 1.0 - total_target_weight)
            if neutral_weight:
                mixture += neutral_weight * self.ambiguity_neutral_prob
            probs.append(np.maximum(mixture, 1e-300))

        if probs:
            return np.stack(probs), np.ones(len(probs), dtype=float)
        logger.warning("[Allele] Error: Empty reads for typing (or Maybe read depth is too low)")
        return np.array([]), np.array([], dtype=float)

    def reads2AlleleProb(self, reads: list[PairRead]) -> FloatNdArray:
        """Position/Negative variants in reads -> allele probability matrix."""
        return self.reads2AlleleProbAndWeights(reads)[0]

    def typing(self, cn: int) -> TypingResult:
        """
        Typing cn alleles.

        Returns:
          The top-n allele-set are best fit the reads (with maximum probility).
            Each set has CN alleles.
        """
        if cn < 1:
            raise ValueError(f"CN should be >= 1, got {cn}")

        if self.mixture_likelihood and cn > 1 and self.force_homo is None:
            return self.typingMixture(cn)

        # decide homo/hetero if not forced
        #
        # NOTE: this pre-gate is load-bearing and must NOT be replaced by
        # "score both pools and let the likelihood decide". The combination
        # score in addCandidate() is
        #     score(S) = sum_reads w_r * max_{a in S} log P(read | a)
        # so for a repeated allele {A,A} the max degenerates to log P(read|A)
        # while any distinct pair {A,B} can only tie or beat it. Homozygous and
        # heterozygous candidates therefore live on incomparable scales and a
        # merged ranking always collapses to the heterozygous branch.
        # Making the two comparable requires changing the per-genotype likelihood itself -- see mixture_likelihood.
        if self.force_homo is None:
            homo = isHomozygous(self.reads, self.variants, cn)
        else:
            homo = self.force_homo

        self.result = []
        if homo:
            self.addCandidate()
            self.addHomoResultForCn(cn)
        else:
            for _ in range(cn):
                self.addCandidate()
            # self.result[-1].print()

        self.result[-1].print()
        return self.result[-1]

    def typingMixture(self, cn: int) -> TypingResult:
        """
        Rank CN-allele genotypes with an explicit mixture likelihood.

        The default score, `sum_reads max_{a in S} log P(read | a)`, lets every
        read pick whichever copy suits it best. That is monotone in the number
        of *distinct* alleles, so a homozygous genotype {A,A} (whose max
        collapses to the single-allele likelihood) can never beat a
        heterozygous one, and homo/hetero must be pre-decided by the
        `isHomozygous` heuristic instead of by the data.

        Modelling the CN copies as an equal-weight mixture removes that
        asymmetry:

            P(read | S) = mean_{a in S} P(read | a)

        which still reduces to P(read | A) when S = {A, A}, so both hypotheses
        are scored on one comparable scale. The greedy max-combination search is
        kept as the candidate *generator* and every homozygous genotype is added
        to the shortlist, then the whole pool is rescored and re-ranked here.
        """
        exhaustive_ids = self.exhaustiveGenotypes(cn)
        if exhaustive_ids is not None:
            # No search bias at all: every genotype is scored.
            self.result = []
            result = self.scoreGenotypes(exhaustive_ids)
            self.result.append(result)
            result.print()
            return result

        self.result = []
        for _ in range(cn):
            self.addCandidate()
        hetero_ids = self.result[-1].allele_id
        if not hetero_ids.size:
            return self.result[-1]

        homo_ids = np.repeat(self.candidate_index[:, None], cn, axis=1)
        candidate_ids = np.concatenate([homo_ids, hetero_ids], axis=0)
        candidate_ids = candidate_ids[self.uniqueAllele(candidate_ids)]

        result = self.scoreGenotypes(candidate_ids)
        self.result.append(result)
        result.print()
        return result

    def exhaustiveGenotypes(self, cn: int) -> IdArray | None:
        """
        Every unordered CN-allele genotype, or None when that is too many.

        The greedy search in addCandidate() extends a partial genotype by
        whichever allele most improves the max-combination score, so a true
        genotype whose *first* allele does not rank well on its own can be
        dropped before the pair is ever formed. For CN=2 the whole space is
        only n(n+1)/2 genotypes, small enough to score directly and remove the search from the error budget.
        """
        if cn != 2 or self.mixture_genotype_limit <= 0:
            return None
        ids = self.candidate_index
        if not ids.size:
            return None
        n_pairs = ids.size * (ids.size + 1) // 2
        if n_pairs > self.mixture_genotype_limit:
            return None
        first, second = np.triu_indices(ids.size)
        return np.stack([ids[first], ids[second]], axis=1)

    def mixtureLogProb(self, allele_ids: IdArray) -> FloatNdArray:
        """
        log10 P(read | genotype) for an equal-weight mixture over the CN copies.

        Returns an array of size read x genotype. Computed with the standard
        max-shift so the intermediate powers stay in range.
        """
        per_allele = self.log_probs[:, allele_ids]         # read x genotype x CN
        peak = per_allele.max(axis=2, keepdims=True)
        rel_mean = np.power(10.0, per_allele - peak).mean(axis=2, keepdims=True)
        mixed = (peak + np.log10(rel_mean))[:, :, 0]       # read x genotype
        if not self.outlier_prob:
            return mixed

        # An outlier component: with probability `outlier_prob` the read did not
        # come from this genotype at all, so its likelihood falls back to a
        # background rather than to whatever the chosen copies happen to give.
        # The background is the read's best fit over every allele of the gene --
        # a read that no copy explains still had to come from somewhere -- which
        # caps how much any single read can separate two genotypes at
        # log10(1/outlier_prob). Without it one cross-mapped read outvotes
        # hundreds of ordinary ones.
        eps = self.outlier_prob
        background = self.log_probs.max(axis=1, keepdims=True)   # read x 1
        a = mixed + np.log10(1.0 - eps)
        b = background + np.log10(eps)
        hi = np.maximum(a, b)
        return hi + np.log10(np.power(10.0, a - hi) + np.power(10.0, b - hi))

    def scoreGenotypes(self, allele_ids: IdArray) -> TypingResult:
        """
        Score and rank explicit CN-allele genotypes under the mixture model.

        `distinct_allele_penalty` charges each extra distinct allele a fixed
        log-likelihood cost. A heterozygous genotype is a strictly richer model
        than a homozygous one -- {A,A} is the special case B=A of {A,B} -- so an
        unpenalised maximum-likelihood comparison structurally prefers the
        heterozygous hypothesis, and any second allele that mops up
        error/cross-mapped reads looks like an improvement. The penalty is the
        usual complexity term that makes the comparison a model *selection*
        rather than a pure fit contest.
        """
        cn = allele_ids.shape[1]
        mixture_prob = self.mixtureLogProb(allele_ids)                # read x genotype
        value = (mixture_prob * self.read_weights[:, None]).sum(axis=0)
        if self.class_size_penalty and self.allele_class_size.size:
            value = value - self.class_size_penalty * self.allele_class_size[
                allele_ids
            ].sum(axis=1)
        if self.divergence_penalty and self.allele_divergence.size:
            value = value - self.divergence_penalty * self.allele_divergence[
                allele_ids
            ].sum(axis=1)
        if self.distinct_allele_penalty:
            distinct = np.array(
                [len(set(ids)) for ids in allele_ids], dtype=float
            )                                                         # genotype
            value = value - self.distinct_allele_penalty * (distinct - 1.0)

        per_allele = self.log_probs[:, allele_ids]                    # read x genotype x CN
        value_sum_indv = (
            per_allele * self.read_weights[:, None, None]
        ).sum(axis=0)                                                 # genotype x CN

        # Read-to-copy assignment for the abundance evenness term stays
        # max-based: it answers "which copy does this read look like", which is
        # still well defined under the mixture score.
        belong = np.equal(per_allele, per_allele.max(axis=2, keepdims=True))
        belong_norm = belong / belong.sum(axis=2, keepdims=True)
        fraction = (
            belong_norm * self.read_weights[:, None, None]
        ).sum(axis=0) / self.read_weights.sum()                       # genotype x CN

        return TypingResult(
            n=cn,
            value=value,
            value_sum_indv=value_sum_indv,
            allele_id=allele_ids,
            allele_name=self.mapAlleleIDs(allele_ids),
            allele_prob=mixture_prob,
            fraction=fraction,
            fraction_uniq=np.ones(fraction.shape),
        ).sortByScoreAndEveness(preserve_topn=self.top_n)

    def addHomoResultForCn(self, cn: int) -> None:
        """Add homozygous result for copy number > 1."""
        if cn > 1:
            homo_result = self.createHomoResult(self.result[0], cn)
            assert homo_result is not None
            self.result.append(homo_result)

    def mapAlleleIDs(self, list_ids: IdArray) -> list[list[str]]:
        """id (m x n np array) -> name (m list x n list of str)"""
        return [[self.id_to_allele[id] for id in ids] for ids in list_ids]

    @staticmethod
    def createHomoResult(cn1_result: TypingResult, cn: int) -> TypingResult:
        """
        Generate homozygous typing result with CN copies from CN=1 result.
        Used when sample is homozygous to replicate the same allele n times.

        Parameters:
            cn1_result: Typing result with CN=1 (single allele)
            cn: Target copy number (> 1)
        Returns:
            TypingResult with cn copies of the allele
        Raises:
            ValueError: If cn <= 1
        """
        if cn <= 1:
            raise ValueError(f"CN should be > 1, got {cn}")

        # Replicate the single allele cn times
        new_allele_id = np.repeat(cn1_result.allele_id, cn, axis=1)
        new_allele_name = [[name[0]] * cn for name in cn1_result.allele_name]

        result = TypingResult(
            n=cn,
            value=cn1_result.value * cn,  # Scale likelihood by CN
            value_sum_indv=np.repeat(cn1_result.value_sum_indv, cn, axis=1),
            allele_id=new_allele_id,
            allele_name=new_allele_name,
            allele_prob=cn1_result.allele_prob,
            fraction=np.ones((len(cn1_result.value), cn)) / cn,
            fraction_uniq=np.ones((len(cn1_result.value), cn)) / cn,
        )
        return result

    @staticmethod
    def uniqueAllele(data: IdArray) -> BoolArray:
        """
        Unique the allele set, return the mask.

        The boolean in the mask: 1 for unqiue allele set 0 for non-unique.

        Example:
          * data [[0,1], [1,0], [2,0], [2,2], [2,0], [1,0]]
          * return [1, 0, 1, 1, 0, 0]
        """
        s = set()
        index_unique = []
        for ids in data:
            ids = tuple(sorted(ids))
            if ids in s:
                index_unique.append(False)
            else:
                s.add(ids)
                index_unique.append(True)
        return np.array(index_unique)

    def addCandidate(
        self, candidate_allele: Optional[list[str]] = None
    ) -> TypingResult:
        """
        The step of finding the maximum likelihood allele-set that can fit all reads

        Once call this function, the number alleles in the allele set increate 1.
        And the result will be saved in `.result`.

        Parameters:
            candidate_allele: The candidate alleles for this iteration
                              set it None for selecting all alleles
        Returns:
            The result of this iteration
        """
        if not self.probs.shape[0]:
            logger.warning("[Allele] Empty reads for typing. Skip")
            cn = len(self.result) + 1
            self.result.append(TypingResult(
                n              = cn,
                value          = np.array([]),
                value_sum_indv = np.empty((0, cn)),
                allele_id      = np.empty((0, cn), dtype=int),
                allele_name    = [],
                allele_prob    = np.empty((0, 0)),
                fraction       = np.empty((0, cn)),
                fraction_uniq  = np.empty((0, cn)),
            ))
            return self.result[-1]

        if candidate_allele is None:
            allele_index: IdArray = self.candidate_index                       # size: allele (selectable)
        else:
            allele_index = np.array(
                [self.allele_to_id[allele] for allele in candidate_allele],
                dtype=int,
            )
                                                                               # size: allele (select partial)
        if not len(self.result):
            # first time: i.e. CN = 1
            allele_1_prob      = self.weighted_log_probs[:, allele_index].sum(axis=0)   # size: allele (selected array)
            allele_1_id        = allele_index[:, None]                         # size: top_n x 1
            # sort by decending order
            allele_1_top_index = np.argsort(allele_1_prob)[::-1][:self.top_n]  # size: top_n (selected array index)
            allele_1_top_id    = allele_1_id[allele_1_top_index]               # size: top_n
            allele_1_top_prob  = self.log_probs[:, allele_1_top_id.flatten()]  # size: reads x top_n
            allele_1_top_value = allele_1_prob[allele_1_top_index]             # size: top_n

            self.result.append(TypingResult(
                n              = 1,
                value          = allele_1_top_value,
                value_sum_indv = allele_1_top_value[:, None],                  # size: top_n x 1
                allele_id      = allele_1_top_id,                              # size: top_n x 1
                allele_name    = self.mapAlleleIDs(allele_1_top_id),           # size: top_n x 1
                allele_prob    = allele_1_top_prob,
                fraction       = np.ones(allele_1_top_id.shape),               # size:  top_n x 1
                fraction_uniq  = np.ones(allele_1_top_id.shape),               # size:  top_n x 1
            ))
            return self.result[-1]

        # get previous top-n allele
        allele_n_1_prob = self.result[-1].allele_prob  # size: read x top_n
        allele_n_1_id   = self.result[-1].allele_id    # size: top_n x CN

        # Maximum
        # (top-n x (allele-1 ... allele-n-1)) x (allele_1 ... allele_m)
        allele_n_prob = np.maximum(self.log_probs[:, allele_index],
                                   allele_n_1_prob.T[:, :, None])             # size: top_n x read x allele
        allele_n_prob = (
            allele_n_prob * self.read_weights[None, :, None]
        ).sum(axis=1).flatten()                                               # size: (top_n * allele)

        # Mean
        # cn = len(self.result)
        # allele_n_prob = self.log_probs[:, allele_index] \
        #                 + allele_n_1_prob.T[:, :, None] * cn                  # size: top_n x read x allele
        # allele_n_prob = allele_n_prob.sum(axis=1).flatten() / (cn + 1)        # size: top_n

        # create id (size: top_n * allele x n) of the allele_n_prob
        allele_n_id = np.hstack(
            [
                # [[1],[3],[5]] -> [[1],[3],[5],[1],[3],[5]]
                np.repeat(allele_n_1_id, len(allele_index), axis=0),
                # [1,3,5] -> [1,3,5,1,3,5]
                np.tile(allele_index, len(allele_n_1_id))[:, None],
            ]
        )

        # unique the allele set
        unique_id_index    = self.uniqueAllele(allele_n_id)
        allele_n_id        = allele_n_id[unique_id_index]
        allele_n_prob      = allele_n_prob[unique_id_index]

        # top-n result
        # allele_n_top_index = np.argsort(allele_n_prob)[::-1][:self.top_n]    # size: top_n
        allele_n_top_index = np.argsort(allele_n_prob)[::-1][:max(self.top_n, allele_n_prob.shape[0] // 5)]  # size: top_n
        allele_n_top_id    = allele_n_id[allele_n_top_index]                   # size: top_n x CN
        allele_n_top_prob  = self.log_probs[:, allele_n_top_id].max(axis=2)    # read x top_n x CN -> size: read x top-n
        allele_n_top_value = allele_n_prob[allele_n_top_index]                 # size: top_n
        allele_n_top_sum   = (
            self.log_probs[:, allele_n_top_id] * self.read_weights[:, None, None]
        ).sum(axis=0)                                                          # size: top_n
        # print(candidate_allele, allele_n_top_prob.shape)

        # calculate fraction
        belong             = np.equal(self.log_probs[:, allele_n_top_id],
                                      allele_n_top_prob[:, :, None])           # size: reads x top-n x CN (bool)
        # 1/q if q alleles has equal max probility
        belong_norm        = (belong / belong.sum(axis=2)[:, :, None])         # size: reads x top_n x CN (float)
        # sum across read and normalize by n
        total_weight       = self.read_weights.sum()
        allele_n_top_frac  = (
            belong_norm * self.read_weights[:, None, None]
        ).sum(axis=0) / total_weight                                           # size: top_n x CN

        # belong_uniq        = belong * (belong.sum(axis=2) == 1)[:, :, None]    # size: read x top_n x CN
        # allele_n_top_uniq  = belong_uniq.sum(axis=0) / belong.shape[0]         # size top_n x CN
        allele_n_top_uniq  = np.ones(allele_n_top_frac.shape)  # fake          # size top_n x CN

        # sort and save the result
        self.result.append(TypingResult(
            n              = len(self.result) + 1,
            value          = allele_n_top_value,
            value_sum_indv = allele_n_top_sum,
            allele_id      = allele_n_top_id,
            allele_name    = self.mapAlleleIDs(allele_n_top_id),
            allele_prob    = allele_n_top_prob,
            fraction       = allele_n_top_frac,
            fraction_uniq  = allele_n_top_uniq,
        ).sortByScoreAndEveness(preserve_topn=self.top_n))
        # breakpoint()
        return self.result[-1]

    def plot(self, title: str = "") -> list[go.Figure]:
        """Plot the probility of read belonging to allele"""
        probs = self.probs
        norm_probs = probs / probs.sum(axis=1, keepdims=True)
        # log_probs = np.log10(norm_probs)
        # plot prob
        figs = [
            px.imshow(np.log(probs), text_auto=True, aspect="auto", title=title),
            # px.imshow(norm_probs ** 0.1, text_auto=True, aspect="auto"),
            # px.imshow(np.log(norm_probs), text_auto=True, aspect="auto"),
        ]
        # figs.extend([dashbio.Clustergram(
        #     data=probs,
        #     column_labels=allele_names,
        #     hidden_labels='row',
        #     width=2000,
        #     height=1000,
        #     cluster="row",
        # )])
        return figs


class AlleleTypingExonFirst(AlleleTyping):
    """
    Typing exon-variant first to select candidates
    then typing full variants
    """
    def __init__(
        self,
        reads: list[PairRead],
        variants: list[Variant],
        top_n: int = 300,
        exon_only: bool = False,
        candidate_set_threshold: float = 1.,
        variant_correction: bool = True,
        force_homo: bool | None = None,
        exon_weight: float = 1.0,
        ambiguity_likelihood: bool = False,
        ambiguity_neutral_prob: float = 0.999,
        ambiguity_target_weight_power: float = 1.0,
        mixture_refine: bool = False,
        candidate_top_k: int = 1,
        **model_kwargs: object,
    ):
        """
        Extracting exon alleles

        Parameters:
          mixture_refine:
            Score the intron-refinement stage with the mixture likelihood
            instead of the greedy max-combination search. See typingIntron.
          candidate_top_k:
            Always refine at least this many top exon candidates, whatever
            `candidate_set_threshold` admits. See typing().
        """
        # extract exon variants
        exon_variants = [v for v in variants if v.in_exon]
        # intron_variants = [v for v in variants if not v.in_exon]

        # cleanup reads (only exon variant preserved)
        exon_reads = self.removeIntronVariant(reads, exon_variants)
        if variant_correction:  # var_errcorr
            exon_reads = self.errorCorrection(exon_reads)
        exon_reads = self.removeEmptyReads(exon_reads)

        # aggr same alleles that has the same variantset
        variantset_to_allele = self.aggrVariantsByAllele(exon_variants)
        other_allele = self.collectAlleleNames(variants) \
                     - self.collectAlleleNames(exon_variants)
        if other_allele:  # special case
            variantset_to_allele[tuple()] = sorted(other_allele)
        self.allele_group = {
            "|".join(alleles): alleles for alleles in variantset_to_allele.values()
        }
        exon_variants = self.removeDuplicateAllele(
            variants, self.createInverseMapping(self.allele_group)
        )
        # from pprint import pprint
        # pprint(self.allele_group)

        # same as before
        super().__init__(
            exon_reads,
            exon_variants,
            force_homo=force_homo,
            top_n=top_n,
            exon_weight=exon_weight,
            ambiguity_likelihood=ambiguity_likelihood,
            ambiguity_neutral_prob=ambiguity_neutral_prob,
            ambiguity_target_weight_power=ambiguity_target_weight_power,
            **model_kwargs,  # type: ignore[arg-type]
        )
        self.candidate_set_threshold = candidate_set_threshold
        self.mixture_refine = mixture_refine
        self.candidate_top_k = candidate_top_k
        """
        self.first_set_only = candidate_set == "first_score"
        if candidate_set == "same_score":
            self.candidate_set_max_score_ratio = 1.0
        elif candidate_set == "max_score_ratio":
            self.candidate_set_max_score_ratio = candidate_set_threshold
        else:
            self.candidate_set_max_score_ratio = 1.1
        """

        if not exon_only:
            self.full_model: AlleleTyping | None = AlleleTyping(
                reads,
                variants,
                force_homo=force_homo,
                top_n = top_n // 5, # TODO: default = 30
                variant_correction=variant_correction,
                exon_weight=exon_weight,
                ambiguity_likelihood=ambiguity_likelihood,
                ambiguity_neutral_prob=ambiguity_neutral_prob,
                ambiguity_target_weight_power=ambiguity_target_weight_power,
                **model_kwargs,  # type: ignore[arg-type]
                # variant_correction=False,  # no_intron_corr
            )
        else:
            self.full_model = None

    @staticmethod
    def aggrVariantsByAllele(
        variants: list[Variant],
    ) -> dict[tuple[str, ...], list[str]]:
        """variant's alleles to dict[allele's variants, allele]"""
        allele_variants = defaultdict(list)
        for variant in variants:
            for allele in variant.allele:
                allele_variants[allele].append(str(variant.id))
        variantset_to_allele = defaultdict(list)
        for allele, allele_vars in allele_variants.items():
            variantset_to_allele[tuple(sorted(set(allele_vars)))].append(allele)
        return variantset_to_allele

    @staticmethod
    def removeIntronVariant(
        reads: list[PairRead], exon_variants: list[Variant]
    ) -> list[PairRead]:
        """Only exon variants will be preserved"""
        id_map = {v.id: v for v in exon_variants}
        new_reads = copy.deepcopy(reads)
        for read in new_reads:
            read.lpv = [v for v in read.lpv if v in id_map]
            read.lnv = [v for v in read.lnv if v in id_map]
            read.rpv = [v for v in read.rpv if v in id_map]
            read.rnv = [v for v in read.rnv if v in id_map]
        return new_reads

    @staticmethod
    def createInverseMapping(allele_group: dict[str, list[str]]) -> dict[str, str]:
        """{a: [b,c,d]} -> {b:a, c:a, d:a}"""
        allele_map_to_group = {}
        for group, alleles in allele_group.items():
            for allele in alleles:
                allele_map_to_group[allele] = group
        return allele_map_to_group

    @staticmethod
    def removeDuplicateAllele(
        variants: list[Variant], allele_map: dict[str, str]
    ) -> list[Variant]:
        """
        Some alleles are in the same group ({b:a, c:a}),
        so remove it in the variant.allele
        """
        variants = copy.deepcopy(variants)
        for variant in variants:
            variant.allele = list(
                set(filter(None, [allele_map.get(v, "") for v in variant.allele]))
            )
        return variants

    def refineGenotypeIds(self, exon_candidates: list[list[str]]) -> IdArray | None:
        """
        Every genotype the exon stage leaves open, as full-model allele ids.

        The exon stage hands each CN copy a group of alleles that share an exon
        variant set, so the surviving genotype space is the product of those
        groups. It is small -- the groups are one 5-digit class each -- which is
        what makes scoring it directly affordable.

        Returns None when a group is empty or the product exceeds
        `mixture_genotype_limit`, so the caller can fall back to the greedy
        search.
        """
        assert self.full_model
        if not self.full_model.probs.shape[0]:
            return None  # addCandidate owns the empty-reads path
        id_map = self.full_model.allele_to_id
        groups: list[list[int]] = []
        total = 1
        for cand in exon_candidates:
            ids = sorted({id_map[allele] for allele in cand if allele in id_map})
            if not ids:
                return None
            total *= len(ids)
            if total > self.full_model.mixture_genotype_limit:
                return None
            groups.append(ids)
        combos = np.array(list(product(*groups)), dtype=int)
        return combos[self.full_model.uniqueAllele(combos)]

    def typingIntron(
        self, exon_candidates: list[list[str]], genotype_ids: IdArray | None = None
    ) -> AlleleTyping:
        """
        Resolve the suballele inside an exon-determined class.

        The greedy default extends the genotype one copy at a time under
        `sum_reads max_{a in S} log P(read | a)`. That score is monotone in how
        *different* the copies are, and inside a single 5-digit class the
        candidates differ by only a handful of intron variants, so the pair that
        best covers the reads is the pair that is most unlike itself -- a true
        homozygous suballele can never win, because its max collapses to the
        single-allele likelihood.

        `genotype_ids` switches to scoring the whole surviving genotype space
        under the mixture likelihood, which puts homozygous and heterozygous
        suballele pairs on one scale. The caller decides once for every
        candidate rank so the merged ranking in typing() never mixes the two
        scales.
        """
        assert self.full_model
        model = copy.deepcopy(self.full_model)
        if genotype_ids is not None:
            model.result = [model.scoreGenotypes(genotype_ids)]
            return model
        for cand in exon_candidates:
            res = model.addCandidate(cand)
            # res.print()
        return model

    def typing(self, cn: int) -> TypingResult:
        """
        Typing cn alleles.

        Returns:
          The top-n allele-set are best fit the reads (with maximum probility).
            Each set has CN alleles.
        """
        result = super().typing(cn)
        result.setNameGroup(self.allele_group)
        logger.debug("[Allele] Typing exon:")
        result.print()

        # run full typing as before but using selected alleles
        if self.full_model is None:
            # TODO: how to deal with exon-only sequences and
            # how to output (change selectBest() ? )
            return result
        assert cn == result.n

        if not result.value.shape[0]:
            logger.warning("[Allele] Cannot typing with exon-only reads. Typing with exon+intron")
            return self.full_model.typing(cn)

        # all same-score KIR exon allele set
        candidate_result = []
        # `topRank` admits a band that is *multiplicative* on a log-likelihood,
        # so its width scales with the score's magnitude: a gene with more reads
        # gets a wider band and a gene with fewer reads a narrower one, which is
        # backwards -- it is least willing to keep alternatives exactly where the
        # evidence is thinnest.
        #
        # `candidate_top_k` adds a floor that does not depend on the score
        # scale.
        candidate_ranks = sorted(
            set(result.topRank(threshold=self.candidate_set_threshold))
            | set(range(min(self.candidate_top_k, len(result.value))))
        )

        # The two refinement scores are not comparable, and typing() ranks every
        # candidate's genotypes in one merged table, so the choice is made once
        # here: either every candidate refines under the mixture or none does.
        genotype_ids: list[IdArray | None] = [None] * len(candidate_ranks)
        if self.mixture_refine and self.full_model.mixture_likelihood:
            refined = [
                self.refineGenotypeIds(result.allele_name_group[i])
                for i in candidate_ranks
            ]
            if all(ids is not None and ids.size for ids in refined):
                genotype_ids = refined
            else:
                logger.debug(
                    "[Allele] Exon-first: genotype space too large for mixture "
                    "refinement, falling back to the greedy search"
                )

        for k, i in enumerate(candidate_ranks):
            logger.debug(f"[Allele] Exon-first: Typing Intron of candidate {i}")
            full_model = self.typingIntron(
                result.allele_name_group[i], genotype_ids[k]
            )
            self.result.extend(full_model.result)
            candidate_result.append(full_model.result[-1])

        # Merge result and sort it (same sorting method as addCandidate)
        logger.debug(f"[Allele] Intron Candidate {len(candidate_result)} Done")
        result = TypingResult(
            n              = candidate_result[0].n,
            value          = np.concatenate([res.value                for res in candidate_result]),
            value_sum_indv = np.concatenate([res.value_sum_indv       for res in candidate_result]),
            allele_id      = np.concatenate([res.allele_id            for res in candidate_result]),
            allele_name    = list(chain.from_iterable(res.allele_name for res in candidate_result)),
            allele_prob    = np.concatenate([res.allele_prob          for res in candidate_result], axis=1),
            fraction       = np.concatenate([res.fraction             for res in candidate_result]),
            fraction_uniq  = np.concatenate([res.fraction             for res in candidate_result]),  # ignore this
        )
        result = result.sortByScoreAndEveness()
        self.result.append(result)
        logger.debug("[Allele] Typing intron + exon")
        result.print()
        return result


def isHetrozygous(gene: str) -> bool:
    """Decide whether the gene is heterozygous by gene name only"""
    if "2DL1S1" in gene or "2DL5" in gene:
        return True
    return False


def isHomozygous(reads: list[PairRead], variants_map: dict[str, Variant], cn: int) -> bool:
    """
    Determine whether the sample is homozygous for a given gene based on read variants.

    Heuristics:
    - If copy number <= 1, treat as heterozygous (return False).
    - Otherwise, inspect per-position variant support; if we observe convincing
      bi-allelic evidence at any position (second-most allele passes thresholds),
      we treat as heterozygous; else homozygous.
    """
    if cn <= 1:
        return False

    v_record: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    hit_score = 0

    # Tally variant observations per genomic position
    for read in reads:
        for i in chain.from_iterable([read.lpv, read.rpv]):
            v = variants_map[i]
            if v.typ != "deletion":
                v_record[v.pos][str(v.val)] += 1
        for i in chain.from_iterable([read.lnv, read.rnv]):
            v = variants_map[i]
            if v.typ != "deletion":
                v_record[v.pos][f"*{v.val}"] += 1

    # Identify heterozygous positions
    for val in v_record.values():
        if len(val) <= 1:
            continue
        # Ignore positions where all are negative evidence
        if all("*" in key for key in val):
            continue
        counts = sorted(list(val.values()), reverse=True)

        # filter low coverage to avoid sequencing error
        counts = [c for c in counts if c > 3]
        sum_counts = sum(counts)
        # too low coverage: skip decision for this site
        if sum_counts < 20:
            continue
        # filter very minor variant
        hetero_percentage = [c / sum_counts for c in counts if c / sum_counts > 0.1]
        if len(hetero_percentage) == 1:
            continue
        # heterozygous if runner-up fraction is above 1/(2*cn)
        if hetero_percentage[1] > (1 / (cn * 2)):
            hit_score += 1

    return hit_score == 0
