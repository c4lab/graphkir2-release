"""Result files carry the research-use notice, and the pipeline still reads them."""

import pandas as pd

from graphkir.disclaimer import DISCLAIMER, openResult, readResult, writeResult
from graphkir.kir_cn import loadCN
from graphkir.plot import savePlot
from graphkir.utils import mergeAllele, mergeCN
from graphkir2.typing import novelty


def _notice(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    n = len(DISCLAIMER)
    assert lines[:n] == [f"# {line}" for line in DISCLAIMER]
    assert not lines[n].startswith("#")  # once, not repeated by merging
    return lines[n:]


def test_a_table_survives_the_round_trip(tmp_path):
    df = pd.DataFrame({"name": ["a#1"], "alleles": ["KIR2DL1*0030204"], "warnings": ["x"]})
    path = tmp_path / "t.tsv"
    writeResult(df, str(path))
    assert _notice(path)[0] == "name\talleles\twarnings"
    pd.testing.assert_frame_equal(readResult(str(path)), df)
    # what the README tells users to do
    assert list(pd.read_csv(path, sep="\t", comment="#").columns) == list(df.columns)


def test_a_table_without_the_notice_is_still_read(tmp_path):
    path = tmp_path / "cn.tsv"
    path.write_text("gene\tcn\nKIR2DL1S1*BACKBONE\t3\n")
    assert loadCN(str(path)) == {"KIR2DL1S1*BACKBONE": 3}
    with openResult(str(path)) as f:
        assert f.readline() == "gene\tcn\n"


def test_copy_number_files(tmp_path):
    files = []
    for i, cn in enumerate((2, 1)):
        path = tmp_path / f"s{i}.tsv"
        writeResult(pd.DataFrame({"gene": ["KIR3DL3*BACKBONE"], "cn": [cn], "depth": [30.5]}), str(path))
        files.append(str(path))
    assert loadCN(files[0]) == {"KIR3DL3*BACKBONE": 2}
    merged = tmp_path / "cohort.cn.tsv"
    mergeCN(files, str(merged))
    assert _notice(merged)[1] == "KIR3DL3*BACKBONE\t2\t1"


def test_allele_and_novelty_files(tmp_path):
    files = []
    for i in range(2):
        path = tmp_path / f"s{i}.tsv"
        writeResult(pd.DataFrame({"name": [f"out/s{i}.variant.cn"], "alleles": ["KIR2DL1*00302"],
                                  "warnings": [""]}), str(path))
        files.append(str(path))
    merged = tmp_path / "cohort.allele.tsv"
    mergeAllele(files, str(merged))
    assert len(_notice(merged)) == 3
    assert novelty.read_called_alleles(str(merged)) == {"s0": ["KIR2DL1*00302"], "s1": ["KIR2DL1*00302"]}
    report = tmp_path / "cohort.novel.tsv"
    novelty.write_tsv([], str(report))
    assert _notice(report) == ["\t".join(novelty.TSV_COLUMNS)]


def test_plot_file(tmp_path):
    path = tmp_path / "plot.html"
    savePlot(str(path), [])
    assert DISCLAIMER[1] in path.read_text()
