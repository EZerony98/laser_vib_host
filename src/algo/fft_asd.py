"""100 kSPS / 3 s 单边 RMS ASD 与 C68 整数/峰值网格。"""
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 100_000
SAMPLES = 300_000
BINS = 25_600


@dataclass(frozen=True)
class Spectrum:
    asd_int: np.ndarray
    asd_full: np.ndarray

    def __post_init__(self):
        for field in ("asd_int", "asd_full"):
            values = np.asarray(getattr(self, field), dtype=np.float32)
            if values.shape != (BINS,) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{field} 必须为 25,600 个非负有限 ASD 值")
            object.__setattr__(self, field, values)
        if np.any(self.asd_int > self.asd_full):
            raise ValueError("峰值网格低于整数谱线")


@dataclass(frozen=True)
class Calibration:
    signal_mode: str = "ACCELERATION"
    sensitivity_mv_per_g: float = 100.0
    sensitivity_v_per_m_s2: float | None = None
    velocity_mm_s_per_v: float = 1.0
    calibration_gain: float = 1.0
    fft_window: str = "HANN"

    def scale(self):
        if self.signal_mode == "VELOCITY_LDV":
            factors = [self.velocity_mm_s_per_v]
        elif self.signal_mode == "ACCELERATION":
            sensitivity = self.sensitivity_v_per_m_s2
            divisor = self.sensitivity_mv_per_g if sensitivity is None else sensitivity
            if not np.isfinite(divisor) or divisor <= 0:
                raise ValueError("灵敏度必须为正数")
            factors = [(9_806_650.0 if sensitivity is None else 1000.0) / divisor]
        else:
            raise ValueError(f"未知传感器模式 {self.signal_mode}")
        factors.append(self.calibration_gain)
        if not all(np.isfinite(x) and x > 0 for x in factors):
            raise ValueError("增益与速度系数必须为正数")
        return float(np.prod(factors))


def from_voltage(volts, calibration=Calibration()):
    volts = np.asarray(volts, dtype=np.float64)
    if volts.shape != (SAMPLES,) or not np.isfinite(volts).all():
        raise ValueError("需要 300,000 个有效 AIN0 电压采样点")
    if calibration.fft_window == "HANN":
        window = np.hanning(SAMPLES)
    elif calibration.fft_window == "RECTANGULAR":
        window = np.ones(SAMPLES)
    else:
        raise ValueError("未知 FFT 窗")
    signal = (volts - volts.mean()) * calibration.scale()
    raw = np.abs(np.fft.rfft(window * signal)) / np.sqrt(SAMPLE_RATE * np.sum(window**2))
    raw[1:-1] *= np.sqrt(2)
    if calibration.signal_mode == "VELOCITY_LDV":
        raw *= 2 * np.pi * np.fft.rfftfreq(SAMPLES, 1 / SAMPLE_RATE)
    centers = np.arange(BINS) * 3
    full = np.maximum.reduce((raw[np.maximum(0, centers - 1)], raw[centers], raw[centers + 1]))
    return Spectrum(raw[centers], full)
