from contextlib import closing, contextmanager
import csv
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from src.algo.fft_asd import BINS, SAMPLES, Calibration, Spectrum
from src.algo.spectrum_csv import write_spectrum_csv
from src.algo.v34_engine import evaluate
from src.daq.base_driver import Capture
from src.plc.fins_automation import Outcome
from src.storage.sqlite_repo import Repository, RunIdentity
from src.storage.station_records import StationRecords
from src.storage.traceability import Traceability, load_traceability
from src.storage.tray_mapping import ProductMappingNotFoundError


def mapping(cycle, loaded_at):
    return {
        "tray_cycle_id": cycle, "tray_id": "25", "loaded_at": loaded_at,
        "items": [{"tray_slot": i, "product_sn": f"{cycle}-SN{i}"} for i in range(1, 11)],
    }


@contextmanager
def fake_mes():
    traffic = []
    state = {"down": True}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            traffic.append((self.path, self.headers.get("Authorization"),
                            json.loads(body) if "/raw-" not in self.path else body))
            self.send_response(503 if state["down"] else 200)
            self.end_headers()
            self.wfile.write(b'{"id":42}')

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", state, traffic
        finally:
            server.shutdown()
            thread.join()


class TraceabilityTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.repo = Repository(self.root / "live.db")

    def services(self, url=""):
        config = load_traceability(self.root, {
            "mes": {"enabled": bool(url), "base_url": url, "api_token": "mes-fixture"},
            "mapping_api": {"bind_host": "127.0.0.1", "port": 0, "token": "line-fixture"},
        })
        reports = []
        service = Traceability(self.repo, config, reports.append)
        return service, StationRecords(self.repo, self.root, {"export_dir": "exports"}, service)

    def deliver_mapping(self, service, payload, token="line-fixture"):
        request = Request(
            f"http://127.0.0.1:{service.listener.port}/api/v1/tray-mappings",
            method="POST", headers={"X-Line-Token": token, "Content-Type": "application/json"},
            data=json.dumps(payload).encode(),
        )
        with urlopen(request, timeout=2) as response:
            return json.load(response)

    def test_runin_binding_can_be_received_and_late_resend_cannot_reactivate(self):
        service, _ = self.services()
        service.start()
        self.addCleanup(service.stop)
        first = mapping("A", "2026-12-02T12:00:00+08:00")
        with self.assertRaises(HTTPError) as failure:
            self.deliver_mapping(service, first, token="bad")
        self.assertEqual(failure.exception.code, 401)
        with self.assertRaises(ProductMappingNotFoundError):
            service.mapping.resolve_product(25, 1)
        self.assertEqual(self.deliver_mapping(service, first)["tray_cycle_id"], "A")
        self.deliver_mapping(service, mapping("B", "2026-12-02T13:00:00+08:00"))
        self.deliver_mapping(service, first)
        self.assertEqual(service.mapping.resolve_product("25", 1)["product_sn"], "B-SN1")
        self.assertEqual(service.mapping.resolve_product("25", 1, "A")["product_sn"], "A-SN1")

    def test_old_config_retains_paths_port_and_station(self):
        folder = self.root / "old"
        folder.mkdir()
        legacy = folder / "config.json"
        legacy.write_text(json.dumps({"traceability": {
            "station_code": "SPECTRUM_OLD", "database_path": "data/traceability.db",
            "mapping_api": {"port": 8766, "token": "line-test"},
            "mes": {"base_url": "http://127.0.0.1:12345", "api_token": "mes-test"},
        }}))
        config = load_traceability(self.root, {"legacy_config": str(legacy)})
        self.assertEqual(config["database_path"], (folder / "data/traceability.db").resolve())
        self.assertEqual((config["station_code"], config["mapping_api"]["port"]), ("SPECTRUM_OLD", 8766))
        self.assertEqual(config["mes"]["base_url"], "http://127.0.0.1:12345")

    def test_temporary_factory_mes_address_returns_to_primary_address(self):
        legacy = self.root / "legacy.json"
        legacy.write_text(json.dumps({"traceability": {"mes": {
            "enabled": True, "base_url": "http://192.168.40.40:8000/",
            "raw_waveform_upload_path": "/api/test-records/{record_id}/raw-waveform",
        }}}))
        config = load_traceability(self.root, {}, explicit_path=legacy)
        self.assertEqual(config["mes"]["base_url"], "http://192.168.11.9:8000")
        self.assertTrue(config["mes"]["enabled"])
        self.assertIn("raw_waveform_upload_path", config["mes"])

    def test_upload_retry_persists_and_ret_never_enters_mes(self):
        with fake_mes() as (url, state, traffic):
            service, records = self.services(url)
            service.config["mes"]["raw_waveform_upload_path"] = "/api/test-records/{record_id}/raw-waveform"
            service.mapping.save_mapping_batch(mapping("A", "2026-12-02T12:00:00+08:00"))
            batch = self.repo.begin_batch(25, "C68", "Tester")
            self.repo.begin_position(batch.id, 1)
            identity = RunIdentity("C68", "Tester", "25", 1, batch_id=batch.id)
            records.save(identity, Outcome("RET", 2), archive=False)
            self.assertEqual(self.repo.pending_mes_count(), 0)
            self.assertEqual(self.repo.open_batch(25).pending, 1)
            self.assertEqual([p.name.rsplit("_", 1)[1] for p in self.repo.sn_dir.rglob("*.csv")], ["测试数据.csv"])
            bins = np.full(BINS, 2, dtype=np.float32)
            bins[300] = 90
            peaks = bins.copy()
            peaks[300] = 90.127
            spectrum = Spectrum(bins, peaks)
            voltage = np.random.default_rng(34).normal(scale=0.001, size=SAMPLES)
            capture = Capture("AIN3", spectrum, voltage, Calibration(calibration_gain=1.1))
            result = evaluate(spectrum)
            records.save(identity, Outcome("OK", 1, capture, result, plc_rpm=18034), archive=True)
            row = self.repo.rows()[0]
            self.assertEqual(row["serial"], "A-SN1")
            report = self.repo.archive_path(row["file_prefix"], "测试数据")
            with report.open(encoding="utf-8-sig", newline="") as stream:
                saved, = csv.DictReader(stream)
                self.assertEqual((saved["产品SN"], saved["判定"], saved["PLC 转速 (RPM)"]),
                                 ("A-SN1", "OK", "18034"))
            waveform = self.repo.archived_waveform_path(row)
            self.assertLess(waveform.stat().st_size, 13_000)
            replay = self.repo.capture(row)
            self.assertTrue(replay.compact_spectrum)
            self.assertIsNone(replay.voltage)
            np.testing.assert_allclose(replay.archived_waveform.time, np.arange(300) * .01)
            scale = capture.calibration.scale()
            np.testing.assert_allclose(replay.archived_waveform.raw, voltage[::1000] * scale)
            np.testing.assert_allclose(replay.archived_waveform.analysis, (voltage[::1000] - voltage.mean()) * scale)
            np.testing.assert_allclose(replay.spectrum.asd_full, spectrum.asd_full, atol=.005, rtol=0)
            before = service.mapping.pending_uploads(10)
            self.assertEqual(len(before), 1)
            attachments = before[0]["payload"]["measurements"]
            self.assertEqual(attachments["PLC_RPM"], 18034)
            fft = Path(attachments["raw_spectrum_path"])
            self.assertEqual(fft, self.repo.spectrum_path(row).resolve())
            self.assertTrue(fft.name.startswith("A-SN1_"))
            self.assertLess(fft.stat().st_size, 300_000)
            mes_waveform = Path(attachments["raw_waveform_path"])
            self.assertEqual(mes_waveform, waveform.resolve())
            with mes_waveform.open(encoding="utf-8-sig") as stream:
                self.assertEqual(len(stream.readlines()), 301)
            self.assertEqual(service.sync()[0], 0)
            self.assertEqual(service.mapping.pending_upload_count(), 1)
            self.repo.finish_batch(batch.id, datetime.now().isoformat())
            with self.repo.connect() as db:
                db.execute("UPDATE runs SET time='2000-01-01T00:00:00'")
            service, _ = self.services(url)  # Reopen against the same durable outbox.
            state["down"] = False
            self.assertEqual(service.sync(), (1, ""))
            self.assertEqual(service.mapping.pending_upload_count(), 0)
            heartbeat = next(row for row in reversed(traffic) if row[0] == "/api/stations/heartbeat")
            self.assertEqual(heartbeat[2]["station_code"], "SPECTRUM_01")
            uploaded = [row for row in traffic if row[0] == "/api/test-records"]
            self.assertEqual(len(uploaded), 2)
            self.assertTrue(all(row[1] == "Bearer mes-fixture" for row in uploaded))
            self.assertEqual({row[2]["entity_id"] for row in uploaded}, {before[0]["entity_id"]})
            self.assertEqual(uploaded[-1][2]["payload"]["product_sn"], "A-SN1")
            self.assertIn("raw-spectrum", traffic[-2][0])
            self.assertIn("raw-waveform", traffic[-1][0])
            reopened = Repository(self.repo.path)
            self.assertTrue(all(path.is_file() for path in (report, fft, waveform)))
            self.assertIsNotNone(reopened.capture(reopened.rows()[0]))

    def test_previous_full_csv_archive_still_replays(self):
        spectrum = Spectrum(np.full(BINS, 2), np.full(BINS, 3))
        voltage = np.linspace(-1, 1, SAMPLES)
        calibration = Calibration(calibration_gain=1.5)
        with closing(self.repo.connect()) as db, db:
            db.execute("""INSERT INTO runs(time,source,output,attempts,detail,metrics,raw_saved,spectrum_saved,
                          file_prefix,raw_calibration) VALUES(?, 'AIN3','OK',1,'','{}',1,1,?,?)""",
                       ("2026-12-02T12:00:00", "2026-12-02/previous", json.dumps(asdict(calibration))))
        row = self.repo.rows()[0]
        path = self.repo.archived_waveform_path(row)
        path.parent.mkdir(parents=True)
        np.savetxt(path, np.column_stack((np.arange(SAMPLES) / 100_000, voltage)),
                   fmt=("%.5f", "%.17g"), delimiter=",", header="time_s,volts", comments="")
        write_spectrum_csv(self.repo.spectrum_path(row), spectrum)
        replay = self.repo.capture(row)
        self.assertFalse(replay.compact_spectrum)
        np.testing.assert_array_equal(replay.voltage, voltage)
        np.testing.assert_array_equal(replay.spectrum.asd_int, spectrum.asd_int)
        self.assertEqual(replay.calibration, calibration)

    def test_legacy_raw_npz_still_replays(self):
        spectrum = np.full(BINS, 2, dtype=np.float32)
        voltage = np.linspace(-1, 1, SAMPLES)
        calibration = Calibration(calibration_gain=1.5)
        with closing(self.repo.connect()) as db, db:
            db.execute("""INSERT INTO runs(time,source,output,attempts,detail,metrics,serial,raw_saved)
                          VALUES('2026-12-02T12:00:00','AIN3','OK',1,'','{}','old-SN',1)""")
        path = self.repo.raw_path(1)
        path.parent.mkdir()
        np.savez_compressed(path, asd_int=spectrum, asd_full=spectrum, voltage=voltage,
                            calibration=json.dumps(asdict(calibration)))
        replay = self.repo.capture(self.repo.rows()[0])
        np.testing.assert_array_equal(replay.voltage, voltage)
        self.assertEqual(replay.calibration, calibration)

    def test_legacy_and_new_host_share_pending_uploads_both_directions(self):
        import importlib.util
        source = Path(__file__).resolve().parents[2] / "piezo_ceramic_spectrum/traceability_store.py"
        if not source.is_file():
            self.skipTest("旧项目源码只在开发环境用于兼容性验证")
        spec = importlib.util.spec_from_file_location("legacy_spectrum", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with fake_mes() as (url, state, traffic):
            service, records = self.services(url)
            legacy = module.TraceabilityStore(service.mapping.database_path)
            legacy.save_mapping_batch(mapping("A", "2026-12-02T12:00:00+08:00"))
            old = legacy.save_spectrum_result(
                "25", 1, "SPECTRUM_01", {"spectrum_passed": True, "spectrum_result_code": "0"})
            state["down"] = False
            self.assertEqual(service.sync(), (1, ""))
            self.assertEqual(legacy.pending_uploads(), [])
            self.assertEqual(traffic[-1][2]["entity_id"], old["record_id"])
            batch = self.repo.begin_batch(25, "C68", "Tester")
            self.repo.begin_position(batch.id, 2)
            records.save(RunIdentity(tray="25", position=2, batch_id=batch.id),
                         Outcome("NG", 1), archive=False)
            queued = legacy.pending_uploads()
            self.assertEqual(len(queued), 1)
            self.assertEqual(queued[0]["payload"]["product_sn"], "A-SN2")
            legacy.mark_upload_succeeded(queued[0]["outbox_id"])
            self.assertEqual(service.sync(), (0, ""))
            with self.repo.connect() as db:
                self.assertEqual(db.execute("SELECT status FROM mes_outbox").fetchone(), ("uploaded",))

    def test_active_batch_keeps_mapping_and_later_batch_cannot_reuse_it(self):
        service, records = self.services()
        service.mapping.save_mapping_batch(mapping("A", "2026-12-02T12:00:00+08:00"))
        first = self.repo.begin_batch(25, "C68", "")
        self.repo.begin_position(first.id, 1)
        records.save(RunIdentity(tray="25", position=1, batch_id=first.id), Outcome("OK", 1), archive=False)
        service.mapping.save_mapping_batch(mapping("B", "2026-12-02T13:00:00+08:00"))
        self.repo.begin_position(first.id, 2)
        records.save(RunIdentity(tray="25", position=2, batch_id=first.id), Outcome("NG", 1), archive=False)
        self.assertEqual(self.repo.rows()[0]["serial"], "A-SN2")
        now = datetime.now().isoformat()
        self.repo.finish_batch(first.id, now)
        second = self.repo.begin_batch(25, "C68", "")
        self.repo.begin_position(second.id, 1)
        records.save(RunIdentity(tray="25", position=1, batch_id=second.id), Outcome("OK", 1), archive=False)
        self.assertEqual(self.repo.rows()[0]["serial"], "B-SN1")
        self.repo.finish_batch(second.id, now)
        third = self.repo.begin_batch(25, "C68", "")
        self.repo.begin_position(third.id, 1)
        records.save(RunIdentity(tray="25", position=1, batch_id=third.id), Outcome("OK", 1), archive=False)
        self.assertEqual(self.repo.rows()[0]["serial"], "")
