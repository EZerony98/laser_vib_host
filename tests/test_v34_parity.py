"""Offline chapter 6 parity and a separately invoked two-batch acceptance gate."""
from collections import Counter
import json
from pathlib import Path

import pytest

from src.algo.v34_engine import Zone, evaluate
from src.algo.spectrum_csv import read_spectrum
from tests.fixtures.spectra import CASES, materialize
from tests.golden_reports import BATCHES, REPORTS, load_answers, verify_replay

EXPECTED = json.loads((Path(__file__).parent / "fixtures/chapter6_expected.json").read_text())


@pytest.mark.parametrize("name", CASES)
def test_chapter6_csharp_replay(name, tmp_path):
    ref = EXPECTED["spectrum_" + name]
    result = evaluate(read_spectrum(materialize(tmp_path, name)))
    assert result.zone.value == ref["zone"]
    for key, actual in result.metrics().items():
        assert abs(actual - ref[key]) < 1e-4, (name, key, actual, ref[key])


def test_supplied_reports_have_all_answer_rows():
    if any(not (REPORTS / batch.workbook).is_file() for batch in BATCHES):
        pytest.skip("请将本地答案表放入 tests/fixtures/reports")
    samples, ng = (load_answers(REPORTS / batch.workbook, batch.sheet, batch.count)
                   for batch in BATCHES)
    assert samples.keys().isdisjoint(ng)
    assert Counter(a.zone for a in samples.values()) == {
        Zone.OK: 471, Zone.NG: 51, Zone.WARNING: 39, Zone.SPECKLE: 33, Zone.DEFOCUS: 5,
    }
    assert Counter(a.zone for a in ng.values()) == {
        Zone.NG: 42, Zone.WARNING: 2, Zone.SPECKLE: 1,
    }


@pytest.mark.parametrize("batch", BATCHES, ids=lambda batch: batch.tag)
def test_golden_report_replay(batch, request):
    folder = request.config.getoption(f"--golden-{batch.tag}")
    if not folder:
        pytest.skip(f"等待 {batch.tag} 原始 C68 频谱，使用 --golden-{batch.tag} 指定目录")
    if not (REPORTS / batch.workbook).is_file():
        pytest.fail(f"请将 {batch.workbook} 放入 tests/fixtures/reports", pytrace=False)
    reference = request.config.getoption("--golden-reference")
    verify_replay(batch, Path(folder), Path(reference) if reference else None)
