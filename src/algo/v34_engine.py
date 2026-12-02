"""全频 V3.4，规范第 6 章标量 float 网格和第 9 章 Reg F。"""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .fft_asd import BINS, Spectrum

FREQUENCY = np.arange(BINS)
RESIDUE = FREQUENCY % 300
EXCLUDED = ((RESIDUE <= 12) | (RESIDUE >= 295)
            | ((FREQUENCY >= 17200) & (abs(RESIDUE - 200) <= 4))
            | ((FREQUENCY >= 20600) & (abs(RESIDUE - 274) <= 4))
            | ((FREQUENCY >= 21750) & (FREQUENCY <= 21996)))

ODD = ((1905, 1935), (2135, 2168))
W5 = (3260, 3550)
MID = ((6650, 6960), (8000, 8450), (9360, 9690))
HIGH_A = ((10500, 11600), (12080, 13050))
HIGH_B = ((13440, 13980), (14790, 15360), (16160, 16460))
ULTRA = ((18840, 18960), (19105, 19200), (20215, 20290), (20450, 20560), (24280, 24570))
COMB = (W5, *MID, (10720, 11020), (11400, 11680), (12080, 12380), (12760, 13050),
        HIGH_B[0], (14800, 15360), HIGH_B[2], (17520, 17840), (18840, 19200),
        (20215, 20560), ULTRA[-1])


class Zone(StrEnum):
    OK = "OK_DirectPass"
    NG = "NG_DirectReject"
    LOSS = "Optical_SignalLoss"
    DEFOCUS = "Optical_DefocusNoise"
    SPEED = "Spin_UnpoweredOrOffSpeed"
    SPECKLE = "Retest_HighSpeckleZone"
    WARNING = "Retest_WarningZone"


@dataclass(frozen=True)
class Result:
    zone: Zone
    rules: tuple[float, ...]
    fm: float
    fh: float
    fu: float
    f1x: int
    a300: float
    a600: float
    u30g: float
    sn14790: float
    w5_sn: float
    background: np.ndarray

    @property
    def severity(self):
        return max(self.rules)

    def metrics(self):
        values = dict(zip(("R1", "R2", "R3", "R4", "R5", "R6"), self.rules, strict=True))
        return dict(values, FM=self.fm, FH=self.fh, FU=self.fu, Sev_34=self.severity,
                    A300=self.a300, A600=self.a600, F1X=self.f1x, U30G=self.u30g,
                    SN14790=self.sn14790, W5_sn=self.w5_sn)


def classify(fm, fh, a300, a600, f1x, severity):
    spin = max(a300, a600)
    if fm < 0.35 or (fm < 1 and spin < 20):
        return Zone.LOSS
    if fm >= 100 or fh >= 100:
        return Zone.DEFOCUS
    if spin < 20 or (abs(f1x - 300) > 15 and a300 < 5):
        return Zone.SPEED
    if severity >= 1.05:
        return Zone.NG
    if severity >= 0.70 and fh >= 26:
        return Zone.SPECKLE
    if severity >= 0.90:
        return Zone.WARNING
    return Zone.OK


def peak(values, *windows):
    """Arrays passed here already have the FOC/PWM mask applied."""
    return max(float(values[a:b + 1].max()) for a, b in windows)


def evaluate(spectrum: Spectrum) -> Result:
    integer = spectrum.asd_int
    full = spectrum.asd_full.astype(np.float64)
    fm, fh, fu = (float(integer[a:b].mean(dtype=np.float64)) for a, b in
                  ((4000, 7000), (10500, 16500), (17500, 24500)))
    f1x = int(np.argmax(full[250:351])) + 250
    a300, a600 = peak(full, (294, 306)), peak(full, (594, 608))
    bg = np.full(BINS, np.nan)
    bg[50:-50] = np.median(sliding_window_view(integer, 101)[:, ::5], axis=1)
    # Match the reference's single-precision intermediate arrays before scoring.
    sn = ((full + 2) / np.maximum(bg + 2, np.where(FREQUENCY < 10000, 3.5, 6.5))).astype(np.float32)
    mid = (full / (fm + 5)).astype(np.float32)
    floors = np.where(FREQUENCY < 10000, fm, np.where(FREQUENCY < 17000, fh, fu))
    local = (full / (floors + 5)).astype(np.float32)
    for values in (sn, mid, local):
        values[EXCLUDED] = 0

    w5_sn = peak(sn, W5)
    r1 = max(sum(peak(mid, w) for w in ODD) / 9.2,
             peak(mid, W5) / 2.9 if w5_sn >= 5.5 else 0, w5_sn / 7.2)
    r2 = max(peak(mid, *MID) / 6.35, peak(sn, *MID) / 8.7)
    r3 = max(peak(local, *HIGH_A) / 4.2, peak(sn, *HIGH_A) / 7.2)
    sn14790 = peak(sn, (14770, 14810))
    r4 = max(peak(local, *HIGH_B) / 4.55, peak(sn, *HIGH_B) / 6.3, sn14790 / 3.67)
    u30_pair = sum(peak(sn, w) for w in ULTRA[2:4])
    geom = np.sqrt(full * sn)
    u30g = sum(peak(geom, w) for w in ULTRA[2:4])
    r5 = max(peak(local, *ULTRA) / 6.8, peak(sn, *ULTRA) / 8.5,
             peak(sn, ULTRA[0]) / 5.5, u30_pair / 9.3,
             peak(local, ULTRA[-1]) / 2.55, u30g / 52.3)
    r6 = sum(sorted(peak(sn, w) for w in COMB)[-4:]) / 29
    rules = (r1, r2, r3, r4, r5, r6)
    return Result(classify(fm, fh, a300, a600, f1x, max(rules)), rules,
                  fm, fh, fu, f1x, a300, a600, u30g, sn14790, w5_sn, bg)
