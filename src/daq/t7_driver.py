"""Single-channel LJM acquisition with exact V3.4 record geometry."""
from contextlib import contextmanager
from threading import Event
from time import monotonic

import numpy as np

from src.algo.fft_asd import SAMPLE_RATE, SAMPLES, Calibration, from_voltage
from .base_driver import Capture


def device_settings(config, profile=None):
    name = profile or config["live_profile"]
    settings = {**config, **config["profiles"][name]}
    if settings["sample_rate_hz"] != SAMPLE_RATE or settings["capture_duration_sec"] != 3:
        raise ValueError("V3.4 实机固定要求 100 kSPS × 3 s")
    if not 0 <= settings["ain_channel"] <= 13:
        raise ValueError("T7 模拟输入通道须为 AIN0 至 AIN13")
    if not 1 <= settings["scans_per_read"] <= SAMPLES:
        raise ValueError("无效的 LabJack scans_per_read")
    if settings["resolution_index"] not in (0, 1) or settings["settling_us"] != 0:
        raise ValueError("100 kSPS 要求分辨率档位 0/1，建立时间 0 µs")
    return settings


class T7Driver:
    def __init__(self, settings, calibration=Calibration(), *, ljm=None):
        self.settings = settings
        self.channel = f"AIN{settings['ain_channel']}"
        self.calibration = calibration
        if ljm is None:
            from labjack import ljm
        self.ljm = ljm

    @contextmanager
    def connection(self):
        handle = self.ljm.openS("T7", self.settings["connection_type"], str(self.settings["identifier"]))
        try:
            yield handle
        finally:
            self.ljm.close(handle)

    def probe(self):
        with self.connection() as handle:
            info = self.ljm.getHandleInfo(handle)
            return f"T7 {info[2]} · {self.settings['connection_type']} · {self.channel}"

    def acquire(self, *, cancel=None, deadline=float("inf"), on_samples=None):
        with self.stream(cancel=cancel, deadline=deadline, on_samples=on_samples) as captures:
            return next(captures)

    @contextmanager
    def stream(self, *, cancel=None, deadline=float("inf"), on_samples=None):
        """Keep one native stream across consecutive complete manual windows."""
        cancel = cancel if cancel is not None else Event()
        self.check_deadline(cancel, deadline)
        with self.connection() as handle:
            scans_per_read = self.settings["scans_per_read"]
            addresses = self.configure_stream(handle)
            self.check_deadline(cancel, deadline)
            rate = self.ljm.eStreamStart(handle, scans_per_read, 1, addresses, SAMPLE_RATE)
            try:
                if not np.isfinite(rate) or abs(rate - SAMPLE_RATE) > 0.01:
                    raise ValueError(f"T7 实际采样率 {rate:g} Hz，V3.4 要求 100000 Hz")
                yield self.capture_windows(handle, cancel, deadline, on_samples)
            finally:
                self.ljm.eStreamStop(handle)

    @staticmethod
    def check_deadline(cancel, deadline):
        if cancel.is_set():
            raise InterruptedError("采集已取消")
        if monotonic() >= deadline:
            raise TimeoutError("V3.4 测试超过 8.5 s")

    def configure_stream(self, handle):
        ljm = self.ljm
        cfg = self.settings
        ljm.writeLibraryConfigS("LJM_STREAM_AIN_BINARY", 0)
        ljm.writeLibraryConfigS("LJM_STREAM_SCANS_RETURN", ljm.constants.STREAM_SCANS_RETURN_ALL)
        ljm.writeLibraryConfigS("LJM_STREAM_RECEIVE_TIMEOUT_MS", cfg["stream_receive_timeout_ms"])
        registers = [f"{self.channel}_RANGE", f"{self.channel}_NEGATIVE_CH",
                     "STREAM_RESOLUTION_INDEX", "STREAM_SETTLING_US"]
        values = [cfg["ain_range_volts"], cfg["ain_negative_channel"],
                  cfg["resolution_index"], cfg["settling_us"]]
        ljm.eWriteNames(handle, len(registers), registers, values)
        return ljm.namesToAddresses(1, [self.channel])[0]

    def capture_windows(self, handle, cancel, deadline, on_samples):
        count = 0
        samples = np.empty(SAMPLES)
        size = self.settings["scans_per_read"]
        limit = self.settings["invalid_input_voltage_abs_max"]
        while True:
            self.check_deadline(cancel, deadline)
            values, _, _ = self.ljm.eStreamRead(handle)
            self.check_deadline(cancel, deadline)
            block = np.asarray(values, dtype=np.float64)
            if block.shape != (size,):
                raise ValueError("T7 返回的流采集点数与配置不符")
            offset = 0
            while offset < size:
                used = min(size - offset, SAMPLES - count)
                part = block[offset:offset + used]
                if not np.isfinite(part).all() or (abs(part) > limit).any():
                    raise ValueError("T7 数据含丢样或超量程，当前结果作废，请重测")
                samples[count:count + used] = part
                offset += used
                count += used
                if on_samples is not None:
                    on_samples(part)
                if count == SAMPLES:
                    spectrum = from_voltage(samples, self.calibration)
                    self.check_deadline(cancel, deadline)
                    yield Capture(f"LabJack T7 {self.channel}", spectrum, samples, self.calibration)
                    samples = np.empty(SAMPLES)
                    count = 0
