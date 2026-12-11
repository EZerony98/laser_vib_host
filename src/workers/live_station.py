"""FINS polling owns the station state. One device thread owns the T7 stream."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import logging
from threading import Event
from time import monotonic

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from src.algo.fft_asd import SAMPLE_RATE, SAMPLES, from_voltage
from src.algo.v34_engine import evaluate, spectral_floors
from src.algo.v34_params import FROZEN_V34
from src.daq.base_driver import ac_signal
from src.daq.t7_driver import T7Driver
from src.plc.decisions import REASONS, disposition, retry_delay_ms
from src.plc.fins_automation import AutoSetup, Automation, LegacyFins, Outcome, PlcState
from src.plc.fins_udp import FinsUdpClient
from src.storage.sqlite_repo import RunIdentity
from .manual_acquisition import collect

LOGGER = logging.getLogger(__name__)


def measure(driver, algorithm, cancel, deadline, *, params=FROZEN_V34, on_samples=None, on_retry=None):
    first = None
    for attempt in (1, 2):
        try:
            T7Driver.check_deadline(cancel, deadline)
            capture = driver.acquire(cancel=cancel, deadline=deadline, on_samples=on_samples)
            result = evaluate(capture.spectrum, params)
            T7Driver.check_deadline(cancel, deadline)
            delay = retry_delay_ms(result.zone, algorithm)
            if attempt == 1 and delay:
                first = capture, result
                if on_retry is not None:
                    on_retry(result.zone)
                if cancel.wait(delay / 1000):
                    raise InterruptedError("补采已取消")
                continue
        except Exception as exc:
            return Outcome("RET", attempt, message=str(exc), params=params, first_measurement=first)
        output, reason = disposition(result, attempt, params, final=True)
        return Outcome(output, attempt, capture, result, message=reason, params=params, first_measurement=first)


@dataclass(frozen=True)
class WavePreview:
    time: np.ndarray
    values: np.ndarray
    rms: float
    vpp: float
    unit: str


class PreviewBuffer:
    """Keep the last 1.5 seconds for display while the driver retains full windows."""

    def __init__(self, calibration, publish):
        self.calibration, self.publish = calibration, publish
        self.voltage = np.empty(0)
        self.last = float("-inf")

    def append(self, block):
        self.voltage = np.concatenate((self.voltage, block))[-int(1.5 * SAMPLE_RATE):]
        now = monotonic()
        if now - self.last < 0.18:
            return
        self.last = now
        signal, unit = ac_signal(self.voltage, self.calibration)
        # Preserve positive and negative transients when reducing data for display.
        segment_size = 100
        complete = signal.size // segment_size * segment_size
        segments = signal[:complete].reshape(-1, segment_size)
        indices = np.sort(np.stack((segments.argmin(axis=1), segments.argmax(axis=1)), axis=1), axis=1)
        indices = (np.arange(len(segments))[:, None] * segment_size + indices).ravel()
        indices = np.r_[indices, np.arange(complete, signal.size)]
        self.publish(WavePreview(indices / SAMPLE_RATE, signal[indices],
                                 float(np.sqrt(np.mean(signal**2))), float(np.ptp(signal)), unit))


@dataclass(frozen=True)
class ManualRequest:
    cancel: Event
    identity: RunIdentity
    archive: bool


@dataclass(frozen=True)
class FocusRequest:
    cancel: Event


class FocusBuffer:
    def __init__(self, calibration, publish, *, clock=monotonic):
        self.calibration, self.publish, self.clock = calibration, publish, clock
        self.voltage = np.empty(0)
        self.last = float("-inf")

    def append(self, block):
        self.voltage = np.concatenate((self.voltage, block))[-SAMPLES:]
        now = self.clock()
        if self.voltage.size == SAMPLES and now - self.last >= 0.18:
            fm, fh, _ = spectral_floors(from_voltage(self.voltage, self.calibration))
            self.last = now
            self.publish(fm, fh)


@dataclass(frozen=True)
class StationState:
    plc: PlcState | None
    heartbeat_stale: bool
    device: str
    device_ready: bool
    armed: bool
    paused: bool
    faulted: bool
    running: bool
    done: bool
    batch_id: int | None
    tested: int
    skipped: int
    saved_path: str
    note: str
    retry_ready: bool = False
    interrupted: int = 0


class LiveStation(QThread):
    updated = pyqtSignal(object)
    completed = pyqtSignal(str, str, object)
    manual_captured = pyqtSignal(str, str, object)
    manual_stopped = pyqtSignal(str)
    focus_reading = pyqtSignal(float, float)
    focus_stopped = pyqtSignal(str)
    preview = pyqtSignal(object)
    retrying = pyqtSignal(str)

    def __init__(self, config, daq, calibration, records, parent=None, *,
                 client_factory=FinsUdpClient.from_config, driver_factory=T7Driver):
        super().__init__(parent)
        self.config, self.daq, self.calibration = config, daq, calibration
        self.records = records
        self.client_factory, self.driver_factory = client_factory, driver_factory
        self.auto_setup = None
        self.acquisition_request = None
        self.exiting = Event()
        self.retry_request = Event()
        self.latest_plc: PlcState | None = None

    def set_armed(self, setup: AutoSetup | None):
        if setup is not None and self.acquisition_request is not None:
            return False
        self.retry_request.clear()
        self.auto_setup = setup
        return True

    def retry_current(self):
        if self.auto_setup is not None:
            self.retry_request.set()

    def start_manual(self, identity, archive):
        return self.request_acquisition(ManualRequest(Event(), identity, archive))

    def stop_manual(self):
        request = self.acquisition_request
        if isinstance(request, ManualRequest):
            request.cancel.set()

    def start_focus(self):
        return self.request_acquisition(FocusRequest(Event()))

    def request_acquisition(self, request):
        if self.auto_setup is not None or self.acquisition_request is not None or self.exiting.is_set():
            return False
        self.acquisition_request = request
        return True

    def stop_focus(self):
        request = self.acquisition_request
        if isinstance(request, FocusRequest):
            request.cancel.set()

    def shutdown(self):
        self.auto_setup = None
        request = self.acquisition_request
        if request is not None:
            request.cancel.set()
        self.exiting.set()

    def run(self):
        plc_cfg = self.config["plc_fins"]
        client = self.client_factory(plc_cfg)
        io = LegacyFins(client, plc_cfg)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="LabJack") as pool:
            def submit(cancel, deadline):
                return pool.submit(self.measure, cancel, deadline)

            auto = Automation(io, plc_cfg, submit, self.completed.emit, self.records)
            try:
                self.poll_loop(auto, client, pool)
            finally:
                if auto.armed:
                    auto.stop("上位机退出", fault=False)
                try:
                    auto.flush_command()
                except Exception:
                    LOGGER.exception("关闭时向 PLC 发送停止命令失败")
                client.close()

    def driver(self):
        return self.driver_factory(self.daq, self.calibration)

    def measure(self, cancel, deadline):
        params = self.records.experiment.production_params
        try:
            driver = self.driver()
        except Exception as exc:
            return Outcome("RET", 1, message=str(exc), params=params)
        preview = PreviewBuffer(driver.calibration, self.preview.emit)

        def retry(zone):
            # The second stream starts a new display window.
            preview.voltage = np.empty(0)
            self.retrying.emit(REASONS[zone])

        return measure(driver, self.config["algorithm_v34"], cancel, deadline,
                       params=params, on_samples=preview.append, on_retry=retry)

    def record_manual(self, request):
        try:
            params = self.records.experiment.production_params
            driver = self.driver()

            def publish(outcome):
                plc = self.latest_plc
                if (plc is not None and str(plc.tray) == request.identity.tray
                        and plc.position == request.identity.position):
                    outcome = replace(outcome, plc_rpm=plc.rpm)
                source, detail, run_id = self.records.save(request.identity, outcome,
                                                           archive=request.archive, mode="manual")
                self.manual_captured.emit(source, detail, replace(outcome, run_id=run_id))

            preview = PreviewBuffer(driver.calibration, self.preview.emit)
            return collect(driver, request.cancel, publish, preview.append, params=params)
        except Exception as exc:
            return str(exc)

    def read_focus(self, request):
        try:
            driver = self.driver()
            window = FocusBuffer(driver.calibration, self.focus_reading.emit)
            with driver.stream(cancel=request.cancel, on_samples=window.append) as captures:
                for _ in captures:
                    if request.cancel.is_set():
                        break
        except Exception as exc:
            if not request.cancel.is_set():
                return str(exc)
        return ""

    def poll_loop(self, auto, client, pool):
        cfg = self.config["plc_fins"]
        poll_interval = cfg["poll_interval_ms"] / 1000
        heartbeat_interval = cfg["heartbeat_interval_ms"] / 1000
        heartbeat = 0
        remote_heartbeat = None
        heartbeat_changed = last_tx = 0
        previous = last_setup = None
        device_ready, device_text = False, "正在连接 T7"
        last_probe = float("-inf")
        pending_probe = acquisition_future = None
        while not self.exiting.is_set():
            now = monotonic()
            if pending_probe is not None and pending_probe.done():
                try:
                    device_text = pending_probe.result()
                    device_ready = True
                except Exception as exc:
                    device_ready, device_text = False, str(exc)
                    if previous is None or previous.device != device_text:
                        LOGGER.warning("T7 连接失败：%s", exc)
                pending_probe = None
            if acquisition_future is not None and acquisition_future.done():
                error = acquisition_future.result()
                acquisition_future = None
                focus = isinstance(self.acquisition_request, FocusRequest)
                self.acquisition_request = None
                if error:
                    device_ready, device_text = False, error
                    LOGGER.error("%s失败：%s", "实时对焦" if focus else "手动采集", error)
                stopped = self.focus_stopped if focus else self.manual_stopped
                stopped.emit(error)

            request = self.acquisition_request
            if (request is not None and acquisition_future is None and pending_probe is None
                    and not auto.armed and not auto.worker_busy):
                focus = isinstance(request, FocusRequest)
                if request.cancel.is_set() or not device_ready:
                    self.acquisition_request = None
                    stopped = self.focus_stopped if focus else self.manual_stopped
                    stopped.emit("" if request.cancel.is_set() else "LabJack 尚未就绪")
                else:
                    acquisition_future = pool.submit(self.read_focus if focus else self.record_manual, request)
            if (not auto.armed and not auto.worker_busy and self.acquisition_request is None
                    and pending_probe is None and now - last_probe >= 2):
                pending_probe = pool.submit(lambda: self.driver().probe())
                last_probe = now

            plc = None
            stale = False
            setup = self.auto_setup
            if setup is not None and setup is not last_setup:
                auto.faulted = False
            last_setup = setup
            try:
                plc = self.latest_plc = auto.io.read()
                last_plc = previous.plc if previous is not None else None
                if (last_plc is None or (plc.tray, plc.position, plc.status) !=
                        (last_plc.tray, last_plc.position, last_plc.status)):
                    LOGGER.info("FINS 读取：托盘 %d · 点位 %d · 状态字 0x%04X", plc.tray, plc.position, plc.status)
                now = monotonic()
                if plc.heartbeat != remote_heartbeat:
                    remote_heartbeat = plc.heartbeat
                    heartbeat_changed = now
                stale = now - heartbeat_changed > cfg["heartbeat_timeout_sec"]
                if now - last_tx >= heartbeat_interval:
                    heartbeat = (heartbeat + 1) & 0xFFFF
                    auto.io.write("pc_heartbeat", heartbeat)
                    last_tx = now
                # Reload the request after network reads, which may outlast a click on Stop.
                if self.auto_setup is not setup or self.exiting.is_set():
                    setup = None
                retry = self.retry_request.is_set()
                self.retry_request.clear()
                auto.tick(plc, setup, device_ready and pending_probe is None, monotonic(),
                          is_requested=lambda: self.auto_setup is setup and not self.exiting.is_set(),
                          retry_requested=retry)
            except Exception as exc:
                plc = self.latest_plc = None
                remote_heartbeat = None
                if self.auto_setup is None:
                    if auto.armed:
                        auto.stop("已退出自动化", fault=False)
                else:
                    auto.pause(f"PLC 通信中断 · {exc}")
                client.close()
                note = auto.note if auto.paused else f"PLC 通信中断 · {exc}"
            else:
                note = auto.note

            if setup is not None and auto.faulted and self.auto_setup is setup:
                self.auto_setup = None
                device_ready = False
            batch = auto.batch
            retry_ready = bool(plc and auto.armed and not auto.paused and device_ready
                               and not auto.worker_busy and auto.retest is not None
                               and auto.retest.due is None and auto.at_position(plc, auto.retest.position))
            current = StationState(plc, stale, device_text, device_ready,
                                   auto.armed, auto.paused, auto.faulted, auto.running is not None,
                                   auto.done_at is not None, batch.id if batch else None,
                                   len(batch.results) if batch else 0,
                                   len(batch.skipped(auto.limit, finished=auto.tray_complete)) if batch else 0,
                                   str(auto.saved_path or ""), note, retry_ready,
                                   len(batch.interrupted) if batch else 0)
            if current != previous:
                if note and (previous is None or note != previous.note):
                    LOGGER.info("%s", note)
                if current.saved_path and (previous is None or current.saved_path != previous.saved_path):
                    LOGGER.info("整托报告 %s", current.saved_path)
                self.updated.emit(current)
                previous = current
            self.exiting.wait(max(0, poll_interval - (monotonic() - now)))
