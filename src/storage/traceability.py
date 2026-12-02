"""Run-in mapping reception and independent MES delivery for the spectrum station."""
import csv
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from src.algo.fft_asd import SAMPLE_RATE
from .mes_client import MesSyncClient
from .tray_mapping import TraceabilityStore
from .tray_mapping_api import TrayMappingApiServer

LOGGER = logging.getLogger(__name__)



DEFAULT_MAPPING = {"enabled": True, "bind_host": "0.0.0.0", "port": 8765}
DEFAULT_MES = {
    "enabled": True, "base_url": "http://192.168.11.9:8000",
    "upload_path": "/api/test-records", "heartbeat_path": "/api/stations/heartbeat",
    "timeout_seconds": 3, "sync_interval_seconds": 10, "batch_size": 50,
}

def load_traceability(root, settings):
    root = root.resolve()
    config = {
        "station_code": "SPECTRUM_01", "database_path": "data/traceability.db", **settings,
        "mapping_api": {**DEFAULT_MAPPING, **settings.get("mapping_api", {})},
        "mes": {**DEFAULT_MES, **settings.get("mes", {})},
    }
    configured = config.get("legacy_config") or os.getenv("LASER_VIB_LEGACY_CONFIG")
    if configured:
        legacy_path = (root / configured).resolve()
    else:
        candidates = (root / "config/legacy_spectrum.json", root.parent / "piezo_ceramic_spectrum/config.json")
        legacy_path = next((path for path in candidates if path.is_file()), None)
    if legacy_path is not None:
        previous = json.loads(legacy_path.read_text(encoding="utf-8-sig"))["traceability"]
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
        self.client = MesSyncClient(config["mes"])
        self.station_code = config["station_code"]
        self.listener = None
        self.thread = None
        self.exiting = Event()
        self.state = (False, "idle", {})

    def start(self):
        mapping = self.config["mapping_api"]
        if mapping.get("enabled"):
            token = str(mapping.get("token") or "").strip()
            if token:
                try:
                    self.listener = TrayMappingApiServer(
                        self.mapping, mapping.get("bind_host", "0.0.0.0"), mapping.get("port", 8765), token)
                    self.listener.start()
                except OSError as exc:
                    self.listener = None
                    self.report(f"托盘绑定接收失败 · {exc}")
                else:
                    self.report(f"跑合托盘绑定接收已开启 · TCP {self.listener.port}")
            else:
                self.report("托盘绑定接收未启动 · 请配置旧程序 config.json 或 SPECTRUM_MAPPING_TOKEN")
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
                pending = self.repo.pending_mes_count()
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

    def sync(self):
        connected, status, metadata = self.state
        error = ""
        try:
            self.client.heartbeat(self.station_code, connected, status, metadata)
        except Exception as exc:
            # Still try the result endpoint; heartbeat and record routes may fail independently.
            error = str(exc)
        sent = 0
        limit = max(1, min(100, int(self.config["mes"].get("batch_size", 50))))
        rows = self.repo.pending_mes(limit)
        for row in rows:
            if self.exiting.is_set():
                break
            run_id = row["run_id"]
            try:
                self.upload(row)
            except Exception as exc:
                error = str(exc)
                self.repo.finish_mes(run_id, error)
                if "无法连接" in error or "上传失败" in error:
                    break
            else:
                sent += 1
                self.repo.finish_mes(run_id)
        return sent, error

    def upload(self, row):
        run_id = row["run_id"]
        payload = json.loads(row["payload"])
        measurements = payload["measurements"]
        if row["spectrum_saved"]:
            measurements["raw_spectrum_path"] = str(self.repo.spectrum_path(run_id))
        item = {"outbox_id": row["record_id"], "entity_type": "spectrum_result",
                "entity_id": row["record_id"], "payload": payload}
        if not row["raw_saved"] or not self.config["mes"].get("raw_waveform_upload_path"):
            self.client.upload_outbox_item(item, payload["station_code"])
            return
        capture = self.repo.capture({"id": run_id, "source": row["source"], "raw_saved": 1})
        if capture is None:
            raise FileNotFoundError(f"检测记录 {run_id} 的原始数据缺失")
        if capture.voltage is None:
            self.client.upload_outbox_item(item, payload["station_code"])
            return
        with TemporaryDirectory() as temp:
            waveform = Path(temp) / f"waveform_run_{run_id}.csv"
            with waveform.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "ain_voltage_V"))
                writer.writerows((i / SAMPLE_RATE, f"{value:.10g}") for i, value in enumerate(capture.voltage))
            measurements["raw_waveform_path"] = str(waveform)
            self.client.upload_outbox_item(item, payload["station_code"])
