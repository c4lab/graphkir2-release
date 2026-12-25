"""Entry-point wiring: the default copy-number model, and the novelty report's input."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphkir2.cli import build_config, build_parser
from graphkir2.core.execute import build_namespace
from graphkir2.typing import novelty


def _config(*extra: str):
    return build_config(build_parser().parse_args(["--r1", "a_1.fq.gz", "--r2", "a_2.fq.gz", *extra]))


def test_default_cn_model_is_lcnd():
    assert build_namespace(_config()).cn_algorithm == "LCND"


def test_kde_is_still_selectable():
    assert build_namespace(_config("--cn-algorithm", "KDE")).cn_algorithm == "KDE"


def test_name_only_allele_table_maps_to_its_variant_json(tmp_path: Path):
    prefix = tmp_path / "out._idx.extract._graph"
    name = f"{prefix}.variant.cn_no_multi_depth_p75_LCND_tsv.exonfirst_1"
    table = tmp_path / "SAMPLE1.allele.tsv"
    table.write_text(f"name\talleles\twarnings\n{name}\tKIR2DL1*0030204_KIR3DL2*0020105\t\n")
    called = novelty._read_called(str(table))
    assert list(called) == ["SAMPLE1"]
    alleles, hint = called["SAMPLE1"]
    assert alleles == ["KIR2DL1*0030204", "KIR3DL2*0020105"]
    assert hint == f"{prefix}.variant.json"


def test_calls_without_typing_json_raise_instead_of_writing_an_empty_report(tmp_path: Path):
    table = tmp_path / "S1.allele.tsv"
    table.write_text("id\talleles\nS1\tKIR2DL1*0030204\n")
    with pytest.raises(RuntimeError, match="0 of 1 called copies"):
        novelty.run(str(table), str(tmp_path), str(tmp_path / "S1.novel.tsv"))
