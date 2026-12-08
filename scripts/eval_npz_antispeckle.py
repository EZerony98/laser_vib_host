"""Read complete voltage windows and compare four V3.4 candidates offline."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median
from zipfile import BadZipFile

import numpy as np

from scripts.eval_v34_trials import read_csv, truth_by_sn
from src.algo.antispeckle import FH_COMPARISON, despeckle_mad, envelope_metrics
from src.algo.fft_asd import Calibration, SAMPLE_RATE, SAMPLES, from_voltage
from src.algo.v34_engine import evaluate
from src.plc.decisions import disposition


METHODS = ("V3.4 出厂冻结", "V3.4 + MAD", "V3.4 + FH 补偿 k=0.15", "Hilbert Env_Max")


def scalar(archive, key, fallback):
    value = archive[key].item() if key in archive.files else fallback
    return value.decode("utf-8-sig") if isinstance(value, bytes) else value


def replay(path, calibration, attempts, env_threshold):
    with np.load(path, allow_pickle=False) as archive:
        key = next((key for key in ("volts", "voltage") if key in archive.files), None)
        if key is None:
            raise ValueError("没有原始电压数组")
        voltage = archive[key]
        if voltage.shape != (SAMPLES,) or voltage.dtype.kind not in "fiu" or not np.isfinite(voltage).all():
            raise ValueError("需要 300,000 点真实有限电压")
        if scalar(archive, "sample_rate_hz", SAMPLE_RATE) != SAMPLE_RATE:
            raise ValueError("采样率须为 100 kHz")
        if "calibration" in archive.files:
            calibration = Calibration(**json.loads(scalar(archive, "calibration", "")))
        if calibration is None:
            raise ValueError("缺少标定，请提供 --calibration")
        serial = str(scalar(archive, "sn", "")).strip()
        attempt = scalar(archive, "attempts", attempts)
        if type(attempt) is not int or attempt not in (1, 2):
            raise ValueError("采集次数须为 1 或 2")

    spectrum = from_voltage(voltage, calibration)
    baseline = evaluate(spectrum)
    cleaned, count = despeckle_mad(voltage.astype(np.float64, copy=False))
    clean_result = evaluate(from_voltage(cleaned, calibration))
    compensated = evaluate(spectrum, FH_COMPARISON)
    env = envelope_metrics(cleaned, baseline.f1x)
    env_result = "" if env_threshold is None else ("NG" if env["Env_Max"] >= env_threshold else "OK")
    return {
        "文件": str(path), "产品SN": serial, "采集次数": attempt,
        **dict(zip(METHODS, (disposition(baseline, attempt)[0], disposition(clean_result, attempt)[0],
                             disposition(compensated, attempt, FH_COMPARISON)[0], env_result), strict=True)),
        "FM原始": baseline.fm, "FH原始": baseline.fh, "FM去毛刺": clean_result.fm, "FH去毛刺": clean_result.fh,
        "Sev原始": baseline.severity, "Sev去毛刺": clean_result.severity, "Sev补偿": compensated.severity,
        "替换采样点数": count, **env,
    }


def summarize(rows, truth, env_threshold):
    scored = [(row, truth[row["产品SN"]]) for row in rows if row["产品SN"] in truth]
    for method in METHODS:
        group = [(row[method], label) for row, label in scored if row[method]]
        ok = sum(label == "OK" for _, label in group)
        ng = len(group) - ok
        false_ng = sum(output == "NG" and label == "OK" for output, label in group)
        found_ng = sum(output == "NG" and label == "NG" for output, label in group)
        drops = []
        for floor in ("FM", "FH"):
            if method == METHODS[-1]:
                drops.append("")
                continue
            original = floor + "原始"
            adjusted = floor + "去毛刺" if method == METHODS[1] else original
            changes = [1 - row[adjusted] / row[original] for row in rows if row[original] > 0]
            drops.append(f"{median(changes):.2%}" if changes else "")
        yield {
            "方案": method, "样本数": len(rows), "人工复核OK": ok, "人工复核NG": ng,
            "NG检出率": f"{found_ng / ng:.2%}" if ng else "", "OK误报率": f"{false_ng / ok:.2%}" if ok else "",
            "RET": sum(output == "RET" for output, _ in group),
            "FM降幅中位数": drops[0], "FH降幅中位数": drops[1],
            "Env_Max中位数": median(row["Env_Max"] for row in rows) if method == METHODS[-1] else "",
            "包络离线门限": env_threshold if method == METHODS[-1] else "",
        }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="用已有 NPZ 电压文件回放 V3.4 抗散斑方案")
    parser.add_argument("folder", type=Path, help="已有 NPZ 样本目录")
    parser.add_argument("output", type=Path, help="汇总 CSV")
    parser.add_argument("--details", type=Path, help="可选的逐样本对照 CSV")
    parser.add_argument("--labels", type=Path, help="含 产品SN、复核结果（OK/NG）两列的人工复核 CSV")
    parser.add_argument("--calibration", type=Path, help="NPZ 缺少标定时使用的 calibration.json")
    parser.add_argument("--attempts", type=int, choices=(1, 2), default=1, help="NPZ 缺少采集次数时使用的次数")
    parser.add_argument("--env-threshold", type=float, help="只用于离线复核的 Env_Max 门限")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("样本目录不存在")
    if args.env_threshold is not None and (not isfinite(args.env_threshold) or args.env_threshold <= 0):
        parser.error("包络离线门限须是正数")
    if any(path is not None and path.suffix.lower() != ".csv" for path in (args.output, args.details)):
        parser.error("输出文件须为 CSV")
    if args.details and args.details.resolve() == args.output.resolve():
        parser.error("汇总 CSV 与逐样本 CSV 须使用不同路径")
    if args.labels and any(path is not None and path.resolve() == args.labels.resolve()
                           for path in (args.output, args.details)):
        parser.error("输出文件须与人工复核表使用不同路径")
    try:
        truth = truth_by_sn(read_csv(args.labels, {"产品SN", "复核结果"})) if args.labels else {}
        settings = Calibration(**json.loads(args.calibration.read_text(encoding="utf-8-sig"))) if args.calibration else None
        rows, failures = [], []
        for path in sorted(args.folder.rglob("*.npz")):
            try:
                rows.append(replay(path, settings, args.attempts, args.env_threshold))
            except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
                failures.append(f"{path} · {exc}")
        if not rows:
            raise ValueError("目录里没有可回放的 NPZ 电压样本" + ("\n" + "\n".join(failures) if failures else ""))
        write_csv(args.output, list(summarize(rows, truth, args.env_threshold)))
        if args.details:
            write_csv(args.details, rows)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"回放 {len(rows)} 条，匹配人工复核 {sum(row['产品SN'] in truth for row in rows)} 条，"
          f"跳过 {len(failures)} 个文件")
    for failure in failures:
        print(f"跳过 · {failure}")


if __name__ == "__main__":
    main()
