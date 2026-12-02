from dataclasses import dataclass

import numpy as np

from src.algo.fft_asd import Calibration, Spectrum


def ac_signal(voltage, calibration):
    signal = voltage - voltage.mean()
    if calibration is None:
        return signal, "V"
    units = "mm/s" if calibration.signal_mode == "VELOCITY_LDV" else "mm/s²"
    return signal * calibration.scale(), units


@dataclass(frozen=True)
class Capture:
    source: str
    spectrum: Spectrum
    voltage: np.ndarray | None = None
    calibration: Calibration | None = None
