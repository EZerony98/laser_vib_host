"""Compare saved V3.4 verdicts against manually verified OK/NG labels."""
import argparse
import csv
from math import isfinite
from pathlib import Path


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for header in reader:
            if required.issubset(header):
                return [dict(zip(header, row)) for row in reader if len(row) == len(header)]
    raise ValueError(f"{path} 缺少必要列：{', '.join(sorted(required))}")


def truth_by_sn(labels):
    truth = {}
    for row in labels:
        serial, verified = row["产品SN"].strip(), row["复核结果"].strip().upper()
        if not serial or verified not in {"OK", "NG"} or truth.get(serial, verified) != verified:
            raise ValueError("复核表须包含产品 SN 与一致的 OK/NG 标签")
        truth[serial] = verified
    return truth


def compare(records, labels, envelope_threshold=None):
    truth = truth_by_sn(labels)

    valid = {"OK", "NG", "RET"}
    trials = [("参数试验", "trial_result"), ("去毛刺试验", "clean_result"), ("FH 补偿 k=0.15", "fh015_result")]
    if envelope_threshold is not None:
        if not isfinite(envelope_threshold) or envelope_threshold <= 0:
            raise ValueError("包络离线门限须是正数")
        records = [{**row, "envelope_result": "NG" if float(row["Env_Max"]) >= envelope_threshold else "OK"}
                   if row.get("Env_Max") else row for row in records]
        trials.append((f"包络 ≥ {envelope_threshold:g}", "envelope_result"))
    versions = sorted({row.get("试验参数版本", "") for row in records} - {""})
    for version in versions:
        for name, column in trials:
            matched = [(row, truth[row["产品SN"].strip()]) for row in records
                       if row.get("试验参数版本") == version and row["产品SN"].strip() in truth
                       and row.get("判定") in valid and row.get(column) in valid]
            if matched:
                yield version, name, "正式判定", *score(matched, "判定")
                if all(row.get("frozen_result") in valid for row, _ in matched):
                    yield version, name, "出厂冻结 V3.4", *score(matched, "frozen_result")
                yield version, name, name, *score(matched, column)


def score(matched, column):
    ok = sum(label == "OK" for _, label in matched)
    ng = len(matched) - ok
    false_ng = sum(row[column] == "NG" and label == "OK" for row, label in matched)
    missed_ng = sum(row[column] == "OK" and label == "NG" for row, label in matched)
    return (len(matched), ok, ng, false_ng, missed_ng, sum(row[column] == "RET" for row, _ in matched),
            f"{false_ng / ok:.2%}" if ok else "", f"{missed_ng / ng:.2%}" if ng else "")


def main():
    parser = argparse.ArgumentParser(description="对照生产与旁路试验结果")
    parser.add_argument("records", type=Path, help="频谱检测记录 CSV")
    parser.add_argument("labels", type=Path, help="含 产品SN、复核结果（OK/NG）列的复核 CSV")
    parser.add_argument("output", type=Path, help="保存对照结果的 CSV")
    parser.add_argument("--env-threshold", type=float, help="可选的 Env_Max 离线验证门限")
    args = parser.parse_args()
    try:
        records = read_csv(args.records, {"产品SN", "判定"})
        labels = read_csv(args.labels, {"产品SN", "复核结果"})
        rows = list(compare(records, labels, args.env_threshold))
        if not rows:
            raise ValueError("找不到同时含正式判定、试验判定和人工复核的记录")
        with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("试验版本", "对照组", "方案", "有效记录", "复核OK", "复核NG", "误报NG", "漏报NG",
                             "待复核RET", "误报率", "漏报率"))
            writer.writerows(rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
