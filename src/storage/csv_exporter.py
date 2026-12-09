import csv
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np

from src.algo.fft_asd import BINS, SAMPLE_RATE
from src.algo.v34_params import PRODUCTION_PROFILE
from src.daq.base_driver import ArchivedWaveform, ac_signal
from src.plc.decisions import CATEGORY_LABELS, recorded_category

METRICS = ("RMS", "Vpp", "时域单位", "Sev_34", "F1X", "FM", "FH", "FU", "A300", "A600",
           "R1", "R2", "R3", "R4", "R5", "R6", "U30G", "SN14790", "W5_sn")
WAVEFORM_INTERVAL_SECONDS = 0.01
REPORT_FIELDS = {
    "result_category": "结果分类", "result_reason": "分类原因", "production_profile": "生产参数版本",
    "production_settings": "生产参数摘要",
    "trial_profile": "试验参数版本", "trial_settings": "试验参数", "trial_status": "试验状态",
    "PLC_RPM": "PLC 转速 (RPM)",
}
TRIAL_METRICS = ("trial_zone", "trial_sev", "trial_result", "clean_zone", "clean_result",
                 "FM_clean", "FH_clean", "Sev_clean", "spikes_replaced", "Env_BPFO", "Env_BPFI", "Env_BSF", "Env_Max",
                 "frozen_result", "fh015_sev", "fh015_result")


def report_values(row, metrics):
    values = {"production_profile": PRODUCTION_PROFILE, **metrics,
              "result_category": CATEGORY_LABELS[recorded_category(row["output"], metrics)]}
    return tuple(values.get(key, "") for key in (*REPORT_FIELDS, *TRIAL_METRICS))


def write_records(path, rows, *, summary=()):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        write_record_rows(stream, rows, summary=summary)


def write_record_csv(stream, rows, *, summary=()):
    wrapper = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        write_record_rows(wrapper, rows, summary=summary)
        wrapper.flush()
    finally:
        wrapper.detach()


def write_record_rows(stream, rows, *, summary=()):
    writer = csv.writer(stream)
    if summary:
        writer.writerows(summary)
        writer.writerow(())
    writer.writerow(("时间", "型号", "操作员", "托盘编号", "电机编号", "产品SN", "采集方式", "判定",
                     "采集次数", "判定详情", *METRICS, "数据来源", *REPORT_FIELDS.values(), *TRIAL_METRICS))
    for row in rows:
        metrics = json.loads(row["metrics"])
        mode = "手动" if row["mode"] == "manual" else "自动"
        writer.writerow([row["time"].replace("T", " "), row["model"], row["operator"],
                         row["tray"], row["position"], row["serial"], mode,
                         *(row[key] for key in ("output", "attempts", "detail")),
                         *(metrics.get(key, "") for key in METRICS), row["source"], *report_values(row, metrics)])


def write_waveform_csv(stream, capture, interval=WAVEFORM_INTERVAL_SECONDS):
    voltage = capture.voltage
    stride = max(1, round(interval * SAMPLE_RATE))
    scale = capture.calibration.scale() if capture.calibration is not None else 1.0
    analysis, unit = ac_signal(voltage, capture.calibration)
    raw = voltage[::stride] * scale
    wrapper = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        writer = csv.writer(wrapper)
        writer.writerow(("time_s", f"value_raw_{unit}", f"value_analysis_{unit}"))
        writer.writerows((f"{i * stride / SAMPLE_RATE:.5f}", f"{value:.9g}", f"{ac:.9g}")
                         for i, (value, ac) in enumerate(zip(raw, analysis[::stride])))
        wrapper.flush()
    finally:
        wrapper.detach()


def read_archived_waveform(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        time_col, raw_col, analysis_col = stream.readline().strip().split(",")
        unit = analysis_col.removeprefix("value_analysis_")
        if (time_col != "time_s" or not analysis_col.startswith("value_analysis_")
                or not unit or raw_col != f"value_raw_{unit}"):
            raise ValueError("时域归档 CSV 缺少时间、原始值或分析值")
        time, raw, analysis = np.loadtxt(stream, delimiter=",", ndmin=2).T
    return ArchivedWaveform(time, raw, analysis, unit)


def write_snapshot(path, capture):
    if capture.compact_spectrum:
        write_archived_snapshot(path, capture)
        return
    stride = round(WAVEFORM_INTERVAL_SECONDS * SAMPLE_RATE)
    raw = capture.voltage[::stride] if capture.voltage is not None else ()
    spec = capture.spectrum
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", capture.source))
        writer.writerow(("time_s", "volts", "frequency_hz", "asd_int_mm_s2_sqrt_hz", "asd_full_mm_s2_sqrt_hz"))
        for i in range(max(len(raw), BINS)):
            waveform = (f"{i * stride / SAMPLE_RATE:.5f}", f"{raw[i]:.12g}") if i < len(raw) else ("", "")
            spectrum = (i, f"{spec.asd_int[i]:.9g}", f"{spec.asd_full[i]:.9g}") if i < BINS else ("", "", "")
            writer.writerow((*waveform, *spectrum))


def write_archived_snapshot(path, capture):
    wave = capture.archived_waveform
    samples = len(wave.time) if wave is not None else 0
    unit = wave.unit if wave is not None else ""
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", capture.source))
        writer.writerow(("time_s", f"value_raw_{unit}", f"value_analysis_{unit}",
                         "frequency_hz", "asd_mm_s2_sqrt_hz"))
        for i, asd in enumerate(capture.spectrum.asd_full):
            waveform = (wave.time[i], wave.raw[i], wave.analysis[i]) if i < samples else ("", "", "")
            writer.writerow((*waveform, i, f"{asd:.2f}"))
