"""Run-in mapping reception and independent MES delivery for the spectrum station."""
import csv
import json
import logging
import os
import sqlite3
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from src.algo.fft_asd import SAMPLE_RATE
from src.daq.base_driver import ac_signal
from .mes_client import MesSyncClient
from .tray_mapping import ProductMappingNotFoundError, TraceabilityStore
from .tray_mapping_api import TrayMappingApiServer

LOGGER = logging.getLogger(__name__)



DEFAULT_MAPPING = {"enabled": True, "bind_host": "0.0.0.0", "port": 8765}
DEFAULT_MES = {
    "enabled": True, "base_url": "http://192.168.11.9:8000",
    "upload_path": "/api/test-records", "heartbeat_path": "/api/stations/heartbeat",
    "timeout_seconds": 3, "sync_interval_seconds": 10, "batch_size": 50,
}

def legacy_profile_path(root, config):
    return (root / config["storage"]["sqlite_path"]).parent / "legacy_spectrum_path.json"


def discover_legacy_config(root):
    known = (root / "config/legacy_spectrum.json", root.parent / "piezo_ceramic_spectrum/config.json",
             root.parent / "uvwtest/config.json")
    for path in known:
        if path.is_file():
            return path
    matches = []
    for path in root.parent.glob("*/config.json"):
        try:
            candidate = json.loads(path.read_text(encoding="utf-8-sig")).get("traceability", {})
            if str(candidate.get("station_code", "")).upper().startswith("SPECTRUM") and candidate.get("mapping_api"):
                matches.append(path)
        except (OSError, ValueError, AttributeError):
            continue
    return matches[0] if len(matches) == 1 else None


def load_traceability(root, settings, *, profile_path=None, explicit_path=None):
    root = root.resolve()
    config = {
        "station_code": "SPECTRUM_01", "database_path": "data/traceability.db", **settings,
        "mapping_api": {**DEFAULT_MAPPING, **settings.get("mapping_api", {})},
        "mes": {**DEFAULT_MES, **settings.get("mes", {})},
    }
    remembered = None
    if profile_path is not None and profile_path.is_file():
        try:
            remembered = Path(json.loads(profile_path.read_text(encoding="utf-8"))["legacy_config"])
            if not remembered.is_file():
                LOGGER.warning("记住的旧频谱配置文件已移走，请在界面重新选择：%s", remembered)
                remembered = None
        except (OSError, ValueError, TypeError, KeyError):
            LOGGER.warning("旧频谱配置路径无法读取，请在界面重新选择")
    configured = explicit_path or remembered or config.get("legacy_config") or os.getenv("LASER_VIB_LEGACY_CONFIG")
    legacy_path = (root / configured).resolve() if configured else discover_legacy_config(root)
    config["legacy_config_source"] = legacy_path
    config["local_mapping_path"] = (root / config["database_path"]).resolve()
    if legacy_path is not None:
        original = json.loads(legacy_path.read_text(encoding="utf-8-sig"))
        previous = original["traceability"]
        config["waveform_interval_sec"] = original.get("acquisition", {}).get(
            "raw_waveform_export", {}).get("time_interval_seconds", 0.01)
        config["station_code"] = settings.get("station_code", previous.get("station_code", config["station_code"]))
        old_db = (legacy_path.parent / previous.get("database_path", "data/traceability.db")).resolve()
        if "database_path" not in settings and (legacy_path != root / "config/legacy_spectrum.json" or old_db.is_file()):
            config["database_path"] = old_db
        for name in ("mapping_api", "mes"):
            config[name].update(previous.get(name, {}))
            config[name].update(settings.get(name, {}))
    config["mapping_api"] = dict(config.get("mapping_api", {}))
    config["mes"] = dict(config.get("mes", {}))
    config["mapping_api"]["token"] = os.getenv("SPECTRUM_MAPPING_TOKEN", config["mapping_api"].get("token", ""))
    config["mes"]["api_token"] = os.getenv("MES_API_TOKEN", config["mes"].get("api_token", ""))
    config["database_path"] = (root / config["database_path"]).resolve()
    return config


def result_payload(identity, product, outcome, metrics, station_code):
    slot, cycle = product["tray_slot"], product["tray_cycle_id"]
    record_id = str(uuid5(NAMESPACE_URL, f"spectrum:{cycle}:{slot}"))
    capture = outcome.capture
    asd = capture.spectrum.asd_full if capture else None
    main_peak = int(np.argmax(asd[100:]) + 100) if asd is not None else None
    common = dict(
        spectrum_rms_mm_s2=metrics.get("RMS") if metrics.get("时域单位") == "mm/s²" else None,
        spectrum_vpp_mm_s2=metrics.get("Vpp") if metrics.get("时域单位") == "mm/s²" else None,
        spectrum_dominant_frequency_hz=main_peak,
        spectrum_dominant_amplitude=float(asd[main_peak]) if main_peak is not None else None,
        spectrum_passed=outcome.output == "OK",
        spectrum_result_code="0" if outcome.output == "OK" else "SPECTRUM_LIMIT",
        fft_mode="asd", amplitude_unit="mm/s^2/√Hz",
    )
    return {
        "record_id": record_id, "tray_cycle_id": cycle, "tray_id": product["tray_id"], "tray_slot": slot,
        "product_sn": product["product_sn"], "station_code": station_code,
        "spectrum_tested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **common,
        "measurements": {
            **common, "product_model": identity.model, "quality_rule_version": "V3.4",
            "operator": identity.operator, "scan_rate_hz": SAMPLE_RATE, "captures": outcome.attempts,
            **metrics,
        },
    }


class Traceability:
    def __init__(self, repo, config, report):
        self.repo, self.config, self.report = repo, config, report
        self.mapping = TraceabilityStore(config["database_path"])
        local = config.get("local_mapping_path")
        self.previous_mapping = (TraceabilityStore(local, initialize=False)
                                 if local is not None and local != self.mapping.database_path and local.is_file()
                                 else None)
        self.client = MesSyncClient(config["mes"])
        self.station_code = config["station_code"]
        self.listener = None
        self.thread = None
        self.exiting = Event()
        self.share_lock = Lock()
        self.state = (False, "idle", {})

    def start(self):
        mapping = self.config["mapping_api"]
        if mapping.get("enabled"):
            token = str(mapping.get("token") or "").strip()
            if token:
                try:
                    self.listener = TrayMappingApiServer(
                        self.mapping, mapping.get("bind_host", "0.0.0.0"), mapping.get("port", 8765), token,
                        on_saved=lambda tray: self.report(f"跑合映射 · 已接收托盘 {tray}"))
                    self.listener.start()
                except OSError as exc:
                    self.listener = None
                    self.report(f"跑合映射 · 监听失败 · {exc}")
                else:
                    self.report(f"跑合映射 · 已监听 TCP {self.listener.port} · {self.mapping.database_path}")
            else:
                self.report("跑合映射 · 未配置 · 请选择旧频谱 config.json 或设置接收令牌")
        else:
            self.report("跑合映射 · 已禁用")
        if self.client.enabled and str(self.config["mes"].get("api_token") or "").strip():
            self.thread = Thread(target=self.run, name="spectrum-mes-sync", daemon=True)
            self.thread.start()
        elif self.client.enabled:
            self.report("MES 待配置 · 请提供旧程序 config.json 或 MES_API_TOKEN，本地队列保留")
        else:
            self.report("MES 同步未启用")

    def stop(self):
        self.exiting.set()
        if self.listener:
            self.listener.stop()

    def run(self):
        interval = max(5, float(self.config["mes"].get("sync_interval_seconds", 10)))
        last = None
        while not self.exiting.is_set():
            try:
                sent, error = self.sync()
                pending = self.repo.pending_mes_count() + self.mapping.pending_upload_count()
                note = (f"MES 连接异常 · 待传 {pending} 条 · {error}" if error
                        else f"MES 在线 · 待传 {pending} 条")
                if note != last or sent:
                    self.report(note + (f" · 本轮上传 {sent} 条" if sent else ""))
                last = note
            except Exception as exc:
                if str(exc) != last:
                    self.report(f"MES 同步异常 · {exc}")
                    last = str(exc)
            self.exiting.wait(interval)

    def resolve_product(self, tray, position, cycle=None):
        try:
            return self.mapping.resolve_product(tray, position, cycle)
        except ProductMappingNotFoundError:
            if self.previous_mapping is None:
                raise
            product = self.previous_mapping.resolve_product(tray, position, cycle)
            self.mapping.save_mapping_batch(self.previous_mapping.get_mapping_batch(product["tray_cycle_id"]))
            return self.mapping.resolve_product(tray, position, cycle)

    def share(self, *, run_id=None, limit=100):
        """Make results visible to the old program before either host talks to MES."""
        error = ""
        for candidate in self.repo.pending_mes(limit, run_id=run_id):
            with self.share_lock:
                pending = self.repo.pending_mes(1, run_id=candidate["run_id"])
                if not pending:
                    continue
                row = pending[0]
                try:
                    status = self.share_result(row)
                except (OSError, ValueError, LookupError, sqlite3.Error) as exc:
                    error = str(exc)
                    self.repo.mark_share_failed(row["run_id"], error)
                else:
                    self.repo.mark_mes_shared(row["run_id"], status)
        return error

    def sync(self):
        connected, status, metadata = self.state
        error = self.share()
        try:
            self.client.heartbeat(self.station_code, connected, status, metadata)
        except Exception as exc:
            error = str(exc)
        sent = 0
        limit = max(1, min(100, int(self.config["mes"].get("batch_size", 50))))
        for item in self.mapping.pending_uploads(limit):
            if self.exiting.is_set():
                break
            try:
                receipt = self.client.upload_outbox_item(
                    item, item["payload"].get("station_code") or self.station_code)
            except Exception as exc:
                error = str(exc)
                self.mapping.mark_upload_failed(item["outbox_id"], error)
                if "无法连接" in error or "上传失败" in error:
                    break
            else:
                sent += 1
                self.mapping.mark_upload_succeeded(item["outbox_id"], receipt.get("server_received_at"))
        self.repo.reconcile_shared_uploads(self.mapping.database_path)
        return sent, error

    def share_result(self, row):
        run_id = row["run_id"]
        payload = json.loads(row["payload"])
        measurements = payload["measurements"]
        already_uploaded = row["status"] == "uploaded"
        spectrum = self.repo.spectrum_path(run_id).resolve()
        if row["spectrum_saved"] and spectrum.is_file():
            measurements["raw_spectrum_path"] = str(spectrum)
        if (not already_uploaded and row["raw_saved"]
                and self.config["mes"].get("raw_waveform_upload_path")):
            capture = self.repo.capture({"id": run_id, "source": row["source"], "raw_saved": 1})
            if capture is not None and capture.voltage is not None:
                path = self.repo.waveform_path(run_id).resolve()
                self.repo.write_atomic(path, lambda stream: self.write_waveform(stream, capture))
                measurements["raw_waveform_path"] = str(path)
        try:
            return self.mapping.share_spectrum_result(payload, uploaded=already_uploaded)
        except ProductMappingNotFoundError:
            if self.previous_mapping is None:
                raise
            old_cycle = self.previous_mapping.get_mapping_batch(payload["tray_cycle_id"])
            source = self.previous_mapping.resolve_product(payload["tray_id"], payload["tray_slot"],
                                                           payload["tray_cycle_id"])
            if source["product_sn"] != payload["product_sn"]:
                raise
            self.mapping.save_mapping_batch(old_cycle)
            return self.mapping.share_spectrum_result(payload, uploaded=already_uploaded)

    def write_waveform(self, stream, capture):
        interval = float(self.config.get("waveform_interval_sec", 0.01))
        stride = max(1, round(interval * SAMPLE_RATE))
        ac, unit = ac_signal(capture.voltage, capture.calibration)
        original = ac + (capture.voltage.mean() * capture.calibration.scale()
                         if capture.calibration is not None else capture.voltage.mean())
        wrapper = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        try:
            writer = csv.writer(wrapper)
            writer.writerow(("time_s", f"value_raw_{unit}", f"value_analysis_{unit}"))
            writer.writerows((i / SAMPLE_RATE, f"{original[i]:.10g}", f"{ac[i]:.10g}")
                             for i in range(0, len(ac), stride))
            wrapper.flush()
        finally:
            wrapper.detach()
