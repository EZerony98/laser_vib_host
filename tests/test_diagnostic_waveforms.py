from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.archive_spectrum_month import archive_month
from scripts.eval_npz_antispeckle import replay
from src.algo.fft_asd import SAMPLE_RATE, SAMPLES, Calibration
from src.algo.spectrum_csv import read_spectrum
from src.algo.v34_engine import evaluate
from src.daq.base_driver import Capture
from src.plc.fins_automation import Outcome
from src.storage.diagnostic_waveforms import SHORT_SAMPLES, WaveformTier, short_window
from src.storage.sqlite_repo import Repository, RunIdentity
from src.storage.station_records import StationRecords
from src.workers.live_station import measure
from tests.fixtures.spectra import materialize


class DiagnosticArchiveTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.repo = Repository(self.root / "station.db")
        self.records = StationRecords(self.repo, self.root, {"export_dir": "exports", "diagnostic_waveforms": {}})
        self.addCleanup(self.records.close)
        self.archive = self.records.diagnostics

    def waveform(self, name, voltage):
        spectrum = read_spectrum(materialize(self.root, name))
        return Capture("AIN3", spectrum, voltage, Calibration(calibration_gain=1.2))

    def test_short_window_prefers_an_isolated_spike_and_keeps_midpoint_for_long_wavepackets(self):
        voltage = np.zeros(SAMPLES)
        voltage[20_000:20_100] = 6
        self.assertEqual(short_window(voltage), (141_000, "midpoint"))
        voltage[-50:-47] = 2
        self.assertEqual(short_window(voltage), (SAMPLES - SHORT_SAMPLES, "spike"))

    def test_real_retry_flow_archives_a_pair_and_keeps_compact_csv(self):
        first = self.waveform("speckle", np.zeros(SAMPLES))
        volts = np.zeros(SAMPLES)
        volts[20_000:20_003] = 2
        final = self.waveform("clean", volts)
        fake = SimpleNamespace(acquire=Mock(side_effect=(first, final)))
        cancel = Event()
        with patch.object(cancel, "wait", return_value=False):
            outcome = measure(fake, {}, cancel, monotonic() + 8.5)
        self.assertEqual((outcome.attempts, outcome.output), (2, "OK"))
        _, _, run_id = self.records.save(RunIdentity(model="C68", tray="22", position=10, serial="SN001"),
                                         outcome, archive=True)
        row = self.repo.run(run_id)
        self.archive.jobs.join()
        self.assertEqual(len(self.repo.capture(row).archived_waveform.time), 300)
        with np.load(self.archive.short_path(row), allow_pickle=False) as short:
            self.assertEqual(short["volts"].shape, (18_000,))
            self.assertEqual(short["volts"].dtype, np.float32)
            self.assertEqual(short["start_sample"].item(), 11_000)
            self.assertEqual(short["selection"].item(), "spike")
            self.assertEqual(short["sample_rate_hz"].item(), SAMPLE_RATE)
        pair = sorted(self.archive.full_bundle(row).glob("*.npz"))
        self.assertEqual(len(pair), 2)
        for i, path in enumerate(pair, 1):
            self.assertTrue(path.parent.name.startswith("SN001_"))
            self.assertEqual(path.name, f"A{i}.npz")
            with np.load(path, allow_pickle=False) as raw:
                self.assertEqual(raw["volts"].shape, (SAMPLES,))
                self.assertEqual(raw["attempts"].item(), i)
                self.assertEqual(raw["tray"].item(), "22")
                self.assertEqual(raw["position"].item(), 10)
            self.assertEqual(replay(path, None, 1, None)["采集次数"], i)

    def test_daily_pair_quota_survives_restart(self):
        self.archive.close()
        first = self.waveform("speckle", np.zeros(SAMPLES))
        final = self.waveform("clean", np.zeros(SAMPLES))
        outcome = Outcome("OK", 2, final, evaluate(final.spectrum),
                          first_measurement=(first, evaluate(first.spectrum)))
        today = date.today()
        row = dict(time=f"{today}T08:01:00", mode="production", position=1, model="C68", tray="1", serial="TEST")
        for run in range(8):
            row.update(file_prefix=f"{today}/TEST_{run}", id=run)
            self.archive.save(row, outcome, today=today)
        self.assertEqual(len(list(self.archive.full.root.rglob("*.npz"))), 14)
        self.assertEqual(len(list(self.archive.short.root.rglob("*.npz"))), 8)
        reopened = StationRecords(self.repo, self.root, {"export_dir": "exports", "diagnostic_waveforms": {}})
        reopened.close()
        row.update(file_prefix=f"{today}/TEST_new", id=8)
        reopened.diagnostics.save(row, outcome, today=today)
        self.assertEqual(len(list(reopened.diagnostics.full.root.rglob("*.npz"))), 14)
        self.assertTrue(reopened.diagnostics.short_path(row).is_file())

    def test_rolling_retention_and_byte_cap_touch_only_diagnostic_payloads(self):
        self.archive.close()
        today = date.today()
        root = self.root / "short"
        paths = []
        for ago in (31, 2, 0):
            day = root / str(today - timedelta(days=ago))
            day.mkdir(parents=True)
            path = day / "TEST_180ms.npz"
            path.write_bytes(b"f" * 60)
            paths.append(path)
        note = paths[0].with_name("note.txt")
        note.write_text("保留", encoding="utf-8")
        tier = WaveformTier(root, 100)
        tier.load()
        tier.prune(today - timedelta(days=29))
        self.assertFalse(paths[0].exists())
        self.assertTrue(note.exists())
        self.assertTrue(tier.make_room(20))
        self.assertFalse(paths[1].exists())
        self.assertTrue(paths[2].exists())
        self.assertFalse(tier.make_room(110))
        self.assertTrue(paths[2].exists())


class MonthlyArchiveTest(unittest.TestCase):
    def test_monthly_archive_waits_for_mes_and_history_reads_the_moved_files(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        repo = Repository(root / "station.db")
        dest = (root / "archive").resolve()
        dest.mkdir()
        capture = Capture("AIN3", read_spectrum(materialize(root, "clean")), np.zeros(SAMPLES), Calibration())
        with patch("src.storage.sqlite_repo.datetime", wraps=datetime) as mocked:
            mocked.now.return_value = datetime(2020, 11, 5, 11)
            for serial in ("uploaded", "waiting", "unverified"):
                payload = {"record_id": serial} if serial != "unverified" else None
                repo.save("test", "OK", 1, "", {}, capture,
                          identity=RunIdentity(serial=serial), mes_payload=payload)
            local = repo.save("test", "OK", 1, "", {}, mode="manual")
        uploaded, waiting, unverified = (repo.run(i) for i in (1, 2, 3))
        with closing(repo.connect()) as db, db:
            db.execute("UPDATE mes_outbox SET status='uploaded' WHERE run_id=?", (uploaded["id"],))
            db.execute("UPDATE mes_outbox SET status='shared' WHERE run_id=?", (waiting["id"],))
        self.assertEqual(archive_month(repo, "2020-11", dest), (2, 2, 0))
        self.assertTrue(repo.spectrum_path(uploaded).is_file())
        self.assertEqual(archive_month(repo, "2020-11", dest, apply=True), (2, 2, 0))
        row = repo.run(uploaded["id"])
        self.assertIn(dest / "2020-11", repo.spectrum_path(row).parents)
        self.assertFalse(repo.spectrum_path(uploaded).exists())
        self.assertEqual(len(repo.capture(row).archived_waveform.time), 300)
        self.assertTrue(repo.spectrum_path(waiting).is_file())
        self.assertTrue(repo.spectrum_path(unverified).is_file())
        self.assertIn(dest, repo.archived_file(repo.run(local), "测试数据").parents)
        self.assertEqual(archive_month(repo, "2020-11", dest, apply=True), (2, 2, 0))
