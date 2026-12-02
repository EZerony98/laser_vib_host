import csv
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np

from src.algo.fft_asd import BINS, SAMPLE_RATE

METRICS = ("RMS", "Vpp", "时域单位", "Sev_34", "F1X", "FM", "FH", "FU", "A300", "A600",
           "R1", "R2", "R3", "R4", "R5", "R6", "U30G", "SN14790", "W5_sn")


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
                     "采集次数", "判定详情", *METRICS, "数据来源"))
    for row in rows:
        metrics = json.loads(row["metrics"])
        mode = "手动" if row["mode"] == "manual" else "自动"
        writer.writerow([row["time"].replace("T", " "), row["model"], row["operator"],
                         row["tray"], row["position"], row["serial"], mode,
                         *(row[key] for key in ("output", "attempts", "detail")),
                         *(metrics.get(key, "") for key in METRICS), row["source"]])


def write_waveform_csv(stream, voltage):
    data = np.column_stack((np.arange(len(voltage)) / SAMPLE_RATE, voltage))
    np.savetxt(stream, data, fmt=("%.5f", "%.17g"), delimiter=",", header="time_s,volts", comments="")


def write_snapshot(path, capture):
    raw = capture.voltage
    samples = len(raw) if raw is not None else 0
    spec = capture.spectrum
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", capture.source))
        writer.writerow(("time_s", "volts", "frequency_hz", "asd_int_mm_s2_sqrt_hz", "asd_full_mm_s2_sqrt_hz"))
        for i in range(max(samples, BINS)):
            waveform = (f"{i/SAMPLE_RATE:.5f}", f"{raw[i]:.12g}") if i < samples else ("", "")
            spectrum = (i, f"{spec.asd_int[i]:.9g}", f"{spec.asd_full[i]:.9g}") if i < BINS else ("", "", "")
            writer.writerow((*waveform, *spectrum))
