from pathlib import Path

import numpy as np

from .fft_asd import BINS, Spectrum

GRID_HEADER = "frequency_hz,asd_int_mm_s2_sqrt_hz,asd_full_mm_s2_sqrt_hz"
ARCHIVE_HEADER = "frequency_hz,asd_mm_s2_sqrt_hz"


def read_spectrum(path):
    # C68 metadata may use GBK. Numeric rows are ASCII in both GBK and UTF-8.
    with Path(path).open("rb") as stream:
        header = next(stream, b"").strip().removeprefix(b"\xef\xbb\xbf")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    if header == GRID_HEADER.encode("ascii"):
        if rows.shape != (BINS, 3) or not np.array_equal(rows[:, 0], np.arange(BINS)):
            raise ValueError("V3.4 双网格 CSV 必须逐行包含 0 至 25,599 Hz")
        return Spectrum(rows[:, 1], rows[:, 2])
    if rows.shape[1] != 2 or not np.isfinite(rows).all():
        raise ValueError("频谱 CSV 必须包含频率和有限 ASD 值")
    freq, values = rows.T
    valid = (freq >= 0) & (freq < BINS - 0.5)
    freq, values = freq[valid], values[valid]
    bins = np.rint(freq).astype(int)
    is_integer = abs(freq - bins) < 0.05
    if np.unique(bins[is_integer]).size != BINS:
        raise ValueError("频谱缺少 0 至 25,599 Hz 整数谱线")
    integer = np.zeros(BINS, np.float32)
    full = np.zeros_like(integer)
    np.maximum.at(integer, bins[is_integer], values[is_integer])
    np.maximum.at(full, bins, values)
    return Spectrum(integer, full)


def write_spectrum_csv(path, spectrum):
    data = np.column_stack((np.arange(BINS), spectrum.asd_int, spectrum.asd_full))
    np.savetxt(path, data, fmt=("%d", "%.9g", "%.9g"), delimiter=",", header=GRID_HEADER, comments="")


def write_compact_spectrum_csv(path, spectrum):
    data = np.column_stack((np.arange(BINS), spectrum.asd_full))
    np.savetxt(path, data, fmt=("%d", "%.2f"), delimiter=",", header=ARCHIVE_HEADER, comments="")
