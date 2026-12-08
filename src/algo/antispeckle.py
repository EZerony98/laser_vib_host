from dataclasses import replace

import numpy as np

from src.plc.decisions import disposition
from .fft_asd import Calibration, SAMPLE_RATE, SAMPLES, from_voltage
from .nmb1140_fault import markers
from .v34_engine import evaluate
from .v34_params import FROZEN_V34


FH_COMPARISON = replace(FROZEN_V34, fh_comp_k=0.15)


def isolated_spike_runs(voltage):
    center = np.median(voltage)
    deviation = np.abs(voltage - center)
    threshold = 5 * 1.4826 * np.median(deviation)
    starts, stops = np.flatnonzero(np.diff(np.r_[False, deviation > threshold, False])).reshape(-1, 2).T
    keep = (stops - starts <= 5) & (starts > 0) & (stops < len(voltage))
    return starts[keep], stops[keep], deviation


def despeckle_mad(voltage):
    """Replace only short, interior runs outside the robust voltage envelope."""
    starts, stops, _ = isolated_spike_runs(voltage)
    cleaned = voltage.copy()
    for offset in range(5):
        active = starts + offset < stops
        left, right = starts[active], stops[active]
        fraction = (offset + 1) / (right - left + 1)
        cleaned[left + offset] = (1 - fraction) * voltage[left - 1] + fraction * voltage[right]
    return cleaned, int(np.sum(stops - starts))


def envelope_metrics(voltage, shaft_hz):
    """Score the bearing lines against the surrounding squared-envelope spectrum."""
    if len(voltage) != SAMPLES:
        raise ValueError("包络观测需要完整 3 秒采样")
    freq = np.fft.rfftfreq(SAMPLES, 1 / SAMPLE_RATE)
    band = (freq > 8000) & (freq < 16000)
    band_hz = freq[band]
    taper = np.minimum(1, np.minimum(band_hz - 8000, 16000 - band_hz) / 200)
    analytic_fft = np.zeros(SAMPLES, dtype=np.complex128)
    analytic_fft[np.flatnonzero(band)] = np.fft.rfft(voltage)[band] * (1 - np.cos(np.pi * taper))
    analytic = np.fft.ifft(analytic_fft)
    squared = analytic.real**2 + analytic.imag**2
    env = np.abs(np.fft.rfft((squared - squared.mean()) * np.hanning(SAMPLES)))
    numerical_floor = max(np.finfo(float).eps * env.max(), np.finfo(float).tiny)

    # Work only near the bearing lines, excluding the shaft orders from peak and floor.
    shaft_hz = shaft_hz if 285 <= shaft_hz <= 315 else 300.18
    line_hz = markers(shaft_hz)
    ratios = {}
    for name, widths in (("BPFO", (8, 12)), ("BPFI", (10, 15)), ("BSF", (6, 10))):
        scores = []
        for order, width in enumerate(widths, 1):
            center = line_hz[name] * order
            bins = slice(freq.searchsorted(center - 60), freq.searchsorted(center + 60, side="right"))
            hz, values = freq[bins], env[bins]
            off_shaft = np.abs(hz - np.rint(hz / shaft_hz) * shaft_hz) > 5
            line = np.abs(hz - center) <= width
            peak = values[off_shaft & line].max(initial=0)
            floor = np.median(values[off_shaft & ~line])
            scores.append(float(peak / max(floor, numerical_floor)))
        ratios[f"Env_{name}"] = max(scores)
    return {**ratios, "Env_Max": max(ratios.values())}


def evaluate_experiment(capture, attempts, profile, reference, *, reference_params=FROZEN_V34):
    params = profile.params
    result = evaluate(capture.spectrum, params)
    frozen = reference if reference_params == FROZEN_V34 else evaluate(capture.spectrum)
    compensated = evaluate(capture.spectrum, FH_COMPARISON)
    metrics = {"trial_zone": result.zone.value, "trial_sev": result.severity,
               "trial_result": disposition(result, attempts, params)[0],
               "frozen_result": disposition(frozen, attempts)[0],
               "fh015_sev": compensated.severity,
               "fh015_result": disposition(compensated, attempts, FH_COMPARISON)[0]}
    voltage = capture.voltage
    if voltage is not None and profile.enable_despeckle:
        voltage, count = despeckle_mad(voltage)
        clean = evaluate(from_voltage(voltage, capture.calibration or Calibration()))
        metrics.update(FM_clean=clean.fm, FH_clean=clean.fh, Sev_clean=clean.severity,
                       clean_zone=clean.zone.value, clean_result=disposition(clean, attempts)[0],
                       spikes_replaced=count)
    if voltage is not None and profile.enable_envelope:
        metrics.update(envelope_metrics(voltage, frozen.f1x))
    return metrics
