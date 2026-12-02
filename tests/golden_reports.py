"""Read the delivered Excel answers and evaluate matching C68 spectra."""
from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from openpyxl import load_workbook

from src.algo.v34_engine import Zone, evaluate
from src.algo.spectrum_csv import read_spectrum

REPORTS = Path(__file__).parent / "fixtures/reports"
COLUMNS = {
    "filename": "测试文件", "zone": "V3.4闭环判定", "Sev_34": "V3.4_Sev",
    "FM": "FloorMid(4-7k)", "FH": "FloorHigh(10.5-16.5k)", "FU": "FloorUltra(17.5-24.5k)",
    "R1": "R1_33", "R2": "R2", "R3": "R3", "R4": "R4_33", "R5": "R5_33", "R6": "R6",
    "Z_O": "外圈Z_BPFO", "Z_I": "内圈Z_BPFI", "Z_B": "滚珠保持架Z_BSF",
}
FAULT_SCORES = ("Z_O", "Z_I", "Z_B")
REPORT_ZONES = {
    "OK": Zone.OK, "轻度NG": Zone.NG, "中度NG": Zone.NG, "重度NG": Zone.NG,
    "高散斑条件复测": Zone.SPECKLE, "临界预警复测": Zone.WARNING,
    "高频散斑饱和重测": Zone.DEFOCUS, "光路离焦重测": Zone.DEFOCUS,
    "光路信号丢失待重测": Zone.LOSS, "光路信号丢失重测": Zone.LOSS,
    "未启转/偏速重测": Zone.SPEED,
}


@dataclass(frozen=True)
class Batch:
    tag: str
    workbook: str
    sheet: str
    count: int


BATCHES = (
    Batch("1124", "激光传感器NMB1140轴承故障分型诊断报表_20261124_测试样品599条_V3.4.xlsx",
          "599条全量测试明细", 599),
    Batch("1125", "激光传感器NMB1140轴承故障分型诊断报表_20261125_NG15台_V3.4.xlsx",
          "45条全量测次明细", 45),
)


@dataclass(frozen=True)
class Answer:
    zone: Zone
    metrics: dict[str, float]


def load_answers(path, sheet, count):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook[sheet].values
        header = next(rows)
        cols = {key: header.index(label) for key, label in COLUMNS.items()}
        answers = {}
        for row in rows:
            if all(value is None for value in row):
                continue
            filename = Path(row[cols["filename"]].replace("\\", "/")).name
            assert filename.startswith("spectrum_") and filename.endswith(".csv"), filename
            assert filename not in answers, f"重复文件名 {filename}"
            grade = row[cols["zone"]].strip().replace("（", "(").split("(", 1)[0]
            metrics = {}
            for key in COLUMNS.keys() - {"filename", "zone"}:
                value = row[cols[key]]
                assert isinstance(value, (int, float)) and isfinite(value), (filename, key, value)
                metrics[key] = float(value)
            answers[filename] = Answer(REPORT_ZONES[grade], metrics)
        assert len(answers) == count, f"{sheet} 应有 {count} 条，实际 {len(answers)} 条"
        return answers
    finally:
        workbook.close()


def verify_replay(batch, folder, reference=None):
    answers = load_answers(REPORTS / batch.workbook, batch.sheet, batch.count)
    sources = {}
    for path in folder.rglob("spectrum_*.csv"):
        if path.name in answers:
            assert path.name not in sources, f"原始数据文件重名 {sources[path.name]} 和 {path}"
            sources[path.name] = path
    missing = answers.keys() - sources.keys()
    assert not missing, (
        f"{batch.tag} 找到 {len(sources)}/{batch.count} 条原始频谱，"
        f"缺失样例 {', '.join(sorted(missing)[:3])}"
    )
    exact = None
    if reference is not None:
        exact = json.loads((reference / f"{batch.tag}.json").read_text(encoding="utf-8-sig"))
        assert exact.keys() == answers.keys(), f"{batch.tag} 全精度参考必须与答案表包含相同文件"
    mismatches = Counter()
    examples = []
    for filename, answer in answers.items():
        result = evaluate(read_spectrum(sources[filename]))
        actual = result.metrics()
        errors = {}
        if result.zone != answer.zone:
            errors["zone"] = (result.zone, answer.zone)
        for key, expected in answer.metrics.items():
            # The delivered workbooks store two decimals. Allow half a display unit.
            if key not in FAULT_SCORES and abs(actual[key] - expected) > 0.005 + 1e-10:
                errors[key] = (actual[key], expected)
        if exact is not None:
            expected = exact[filename]
            for key in answer.metrics:
                value = expected[key]
                assert isinstance(value, (int, float)) and isfinite(value), (filename, key, value)
                if key not in actual:
                    errors[key + " 缺少计算实现"] = (None, value)
                elif abs(actual[key] - value) >= 1e-4:
                    errors[key + " 全精度"] = (actual[key], value)
        mismatches.update(errors.keys())
        if errors and len(examples) < 5:
            examples.append((filename, errors))
    assert not mismatches, f"{batch.tag} 不一致计数 {dict(mismatches)}，样例 {examples}"
