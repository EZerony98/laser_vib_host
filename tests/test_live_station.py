from concurrent.futures import Future
import csv
from dataclasses import replace
from datetime import datetime, timedelta
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import os
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from threading import Event, Thread
from time import monotonic

import numpy as np
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.algo.spectrum_csv import read_spectrum
from src.algo.v34_params import ExperimentProfile, FROZEN_V34, V34Params
from src.daq.base_driver import Capture
from src.daq.t7_driver import T7Driver, device_settings
from src.plc.fins_automation import (AutoSetup, Automation, LegacyFins, Outcome, PlcState, PC_START,
                                    PC_STOP, PC_DONE, PC_FAULT, PLC_READY, PLC_COMPLETE, PLC_EMERGENCY)
from src.plc.fins_udp import FinsUdpClient
from src.storage.sqlite_repo import Repository, RunIdentity
from src.storage.station_records import StationRecords
from src.storage.tray_mapping import TraceabilityStore
from src.workers.live_station import measure
from tests.fixtures.spectra import materialize

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = yaml.safe_load((ROOT / "config/settings.yaml").read_text())


class FakeLjm:
    constants = SimpleNamespace(STREAM_SCANS_RETURN_ALL=1)

    def __init__(self, rate=100_000, first_scan=0.0):
        self.calls = []
        self.rate, self.first_scan = rate, first_scan

    def openS(self, *args):
        self.calls.append(("open", args))
        return 5

    def close(self, handle):
        self.calls.append("close")

    def writeLibraryConfigS(self, *args):
        pass

    def eWriteNames(self, handle, count, names, values):
        self.calls.append(tuple(zip(names, values, strict=True)))

    def namesToAddresses(self, count, names):
        return [2 * int(names[0][3:])], [0]

    def eStreamStart(self, handle, count, channels, addresses, rate):
        self.calls.append(("start", count, channels, addresses, rate))
        self.block = np.zeros(count)
        self.block[0] = self.first_scan
        return self.rate

    def eStreamRead(self, handle):
        self.calls.append("read")
        return self.block, 0, 0

    def eStreamStop(self, handle):
        self.calls.append("stop")


class T7IntegrationTest(unittest.TestCase):
    def test_both_wiring_profiles(self):
        for profile, bus, identifier, channel, index in (
            ("legacy_usb", "USB", "ANY", 3, 0),
            ("laser_ethernet", "ETHERNET", "192.168.10.70", 0, 1),
        ):
            with self.subTest(profile=profile):
                fake = FakeLjm()
                config = device_settings(SETTINGS["labjack_t7"], profile)
                capture = T7Driver(config, ljm=fake).acquire()
                self.assertEqual(capture.voltage.shape, (300_000,))
                self.assertEqual(fake.calls[0], ("open", ("T7", bus, identifier)))
                self.assertIn((f"AIN{channel}_RANGE", 10.0), fake.calls[1])
                self.assertIn(("STREAM_RESOLUTION_INDEX", index), fake.calls[1])
                self.assertIn(("start", 20_000, 1, [channel * 2], 100_000), fake.calls)
                self.assertEqual(fake.calls.count("read"), 15)
                self.assertEqual(fake.calls[-2:], ["stop", "close"])

    def test_continuous_stream_keeps_samples_across_record_boundary(self):
        class NumberedLjm(FakeLjm):
            offset = 0

            def eStreamRead(self, handle):
                start = self.offset
                self.offset += len(self.block)
                return np.arange(start, self.offset) / 100_000, 0, 0

        settings = device_settings(SETTINGS["labjack_t7"])
        settings["scans_per_read"] = 16384
        fake = NumberedLjm()
        cancel = Event()
        with T7Driver(settings, ljm=fake).stream(cancel=cancel) as windows:
            first, second = next(windows), next(windows)
            self.assertEqual(first.voltage[-1], 2.99999)
            self.assertEqual(second.voltage[0], 3)
            self.assertEqual(second.voltage[-1], 5.99999)
            cancel.set()
            with self.assertRaises(InterruptedError):
                next(windows)
        self.assertEqual(sum(call[0] == "start" for call in fake.calls if isinstance(call, tuple)), 1)
        self.assertEqual(fake.calls[-2:], ["stop", "close"])

    def test_bad_rate_and_lost_scans_stop_stream(self):
        for fake, message in ((FakeLjm(50_000), "实际采样率"), (FakeLjm(first_scan=-9999), "丢样")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    T7Driver(device_settings(SETTINGS["labjack_t7"]), ljm=fake).acquire()
                self.assertEqual(fake.calls[-2:], ["stop", "close"])

    def test_automatic_retries_measurement_quality_once(self):
        class Cancel(Event):
            def __init__(self):
                super().__init__()
                self.delays = []

            def wait(self, delay):
                self.delays.append(delay)
                return False

        with TemporaryDirectory() as folder:
            cases = {name: read_spectrum(materialize(folder, name))
                     for name in ("clean", "warning", "speckle", "loss", "defocus", "high_b", "off_speed")}
            expected = (
                (("clean",), "OK", []),
                (("high_b",), "NG", []),
                (("off_speed", "clean"), "OK", [0.3]),
                (("off_speed", "off_speed"), "NG", [0.3]),
                (("warning", "high_b"), "NG", [0.2]),
                (("warning", "warning"), "NG", [0.2]),
                (("speckle", "clean"), "OK", [0.2]),
                (("speckle", "speckle"), "NG", [0.2]),
                (("loss", "clean"), "OK", [0.3]),
                (("loss", "loss"), "NG", [0.3]),
                (("defocus", "loss"), "NG", [0.3]),
            )
            # Older station configurations do not have the speed retry flag.
            algorithm = dict(SETTINGS["algorithm_v34"])
            algorithm.pop("auto_insitu_retest_on_speed", None)
            for inputs, output, delays in expected:
                with self.subTest(inputs=inputs):
                    spectra = iter(cases[name] for name in inputs)
                    driver = SimpleNamespace(acquire=lambda **_: Capture("测试输入", next(spectra)))
                    cancel = Cancel()
                    outcome = measure(driver, algorithm, cancel, monotonic() + 8.5)
                    self.assertEqual((outcome.output, outcome.attempts), (output, len(inputs)))
                    self.assertEqual(cancel.delays, delays)


    def test_capture_error_remains_station_retest(self):
        with TemporaryDirectory() as folder:
            loss = Capture("测试输入", read_spectrum(materialize(folder, "loss")))
        for attempts in ((OSError("T7 断开"),), (loss, OSError("T7 断开"))):
            with self.subTest(attempt_count=len(attempts)):
                driver = SimpleNamespace(acquire=Mock(side_effect=attempts))
                cancel = Event()
                with patch.object(cancel, "wait", return_value=False):
                    outcome = measure(driver, SETTINGS["algorithm_v34"], cancel, monotonic() + 8.5)
                self.assertEqual((outcome.output, outcome.attempts), ("RET", len(attempts)))
                self.assertEqual(outcome.message, "T7 断开")
                self.assertIsNone(outcome.result)


class FinsAutomationTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.repo = Repository(Path(folder) / "results.db")
        self.records = StationRecords(self.repo, folder, SETTINGS["storage"])
        self.addCleanup(self.records.close)
        self.writes, self.results, self.jobs, self.cancels = [], [], [], []
        self.setup = AutoSetup("C68", "张工", False)
        self.io = SimpleNamespace(read=lambda: self.plc, write=self.write)
        self.auto = Automation(self.io, SETTINGS["plc_fins"], self.submit, self.report, self.records)

    def write(self, key, value):
        self.writes.append((key, value))
        if key == "pc_command_word" and value == PC_DONE:
            batch = self.repo.open_batch(self.plc.tray)
            self.assertIn(self.plc.position, batch.results, "判定必须先保存，再发 PLC 完成位")

    def report(self, *args):
        self.results.append(args)

    def submit(self, cancel, deadline):
        self.cancels.append(cancel)
        self.jobs.append(Future())
        return self.jobs[-1]

    def step(self, status=PLC_READY, position=1, time=0, tray=101, retry=False, *, half_rpm=None):
        self.plc = PlcState(tray, status, position, 12, half_rpm)
        self.auto.tick(self.plc, self.setup, True, time, retry_requested=retry)

    def bind_tray(self, cycle, loaded_at):
        mapping = TraceabilityStore(self.repo.path.parent / "mapping.db")
        self.records.mapping = mapping.database_path
        mapping.save_mapping_batch({"tray_cycle_id": cycle, "tray_id": "101", "loaded_at": loaded_at.isoformat(),
                                    "items": [{"tray_slot": i, "product_sn": f"{cycle}-SN{i}"}
                                              for i in range(1, 11)]})

    def test_forward_skips_hold_done_and_export_completed_tray(self):
        self.step(position=2)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 0), ("pc_command_word", PC_START)])
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(position=2, time=3)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 4), ("pc_command_word", PC_DONE)])
        self.step(position=2, time=3.1)
        self.assertEqual(len(self.jobs), 1)
        self.step(position=2, status=0, time=3.2)
        self.assertEqual(self.writes[-1], ("pc_command_word", 0))
        self.step(position=5, time=4)
        self.jobs[-1].set_result(Outcome("NG", 2))
        self.step(position=5, time=7)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 4), ("pc_command_word", PC_DONE)])
        self.step(position=5, status=PLC_COMPLETE, time=7.1)
        self.assertEqual(self.writes[-1], ("pc_command_word", 0))
        summary = self.auto.saved_path.read_text(encoding="utf-8-sig")
        self.assertIn('跑合跳过位置,"1,3,4,6,7,8,9,10"', summary)
        self.assertIn("型号,C68,托盘编号,101", summary)
        self.assertIsNone(self.repo.open_batch(101))
        self.step(position=1, tray=102, time=8)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 0), ("pc_command_word", PC_START)])
        self.assertEqual([result[2].output for result in self.results], ["OK", "NG"])

    def test_repeat_speed_failure_completes_ng_and_advances_after_plc_ack(self):
        self.step()
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(time=3)
        self.step(position=2, time=4)
        self.assertEqual(self.writes[-1], ("pc_command_word", PC_START))

        spectrum = read_spectrum(materialize(self.repo.path.parent, "off_speed"))
        driver = SimpleNamespace(acquire=Mock(return_value=Capture("AIN3", spectrum)))
        cancel = self.cancels[-1]
        with patch.object(cancel, "wait", return_value=False):
            final = measure(driver, SETTINGS["algorithm_v34"], cancel, monotonic() + 8.5)
        self.assertEqual(driver.acquire.call_count, 2)
        self.jobs[-1].set_result(final)
        self.step(position=2, time=10.5, half_rpm=0)

        # The prior OK bit stays set and the NG bit stays clear.
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 1 << 1), ("pc_command_word", PC_DONE)])
        batch = self.repo.open_batch(101)
        self.assertEqual(batch.results, {1: "OK", 2: "NG"})
        self.assertIsNone(batch.pending)
        self.assertIsNone(self.auto.retest)
        row = self.repo.rows(limit=1)[0]
        self.assertEqual((row["position"], row["output"], row["attempts"]), (2, "NG", 2))
        self.assertEqual(json.loads(row["metrics"])["PLC_RPM"], 0)
        self.assertIn("未启转或转速偏离", row["detail"])
        self.assertIn("原位重测后仍异常", row["detail"])

        self.step(position=2, time=10.6)
        self.assertEqual(len(self.jobs), 2)
        self.step(position=3, time=10.7)
        self.assertEqual(self.writes[-1], ("pc_command_word", PC_START))
        self.assertEqual(self.auto.running.position, 3)
        self.assertEqual(len(self.jobs), 3)

    def test_capture_errors_keep_same_position_for_retest(self):
        self.step(position=2)
        before = self.writes.copy()
        self.jobs[-1].set_result(Outcome("RET", 1, message="T7 断开"))
        self.step(position=2, time=6.5)
        self.assertEqual(self.writes, before)
        self.assertTrue(self.auto.armed)
        self.assertEqual(self.repo.open_batch(101).pending, 2)
        self.step(position=3, time=7)
        self.assertIn("等待原点位", self.auto.note)
        self.assertEqual(len(self.jobs), 1)
        self.step(position=2, time=7.1)
        self.assertEqual(len(self.jobs), 2)
        self.assertEqual(self.writes, before)
        self.jobs[-1].set_result(Outcome("RET", 1, message="T7 断开"))
        self.step(position=2, time=10)
        self.step(position=2, time=11)
        self.assertEqual(len(self.jobs), 2)
        self.assertIsNone(self.auto.retest.due)
        self.step(position=2, time=12, retry=True)
        self.assertEqual(len(self.jobs), 3)
        self.jobs[-1].set_result(Outcome("NG", 1))
        self.step(position=2, time=15)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 0), ("pc_command_word", PC_DONE)])
        self.assertEqual([result[2].output for result in self.results], ["RET", "RET", "NG"])

    def test_configured_speckle_alarm_stays_at_plc_position_then_pass_can_complete(self):
        spectrum = read_spectrum(materialize(self.repo.path.parent, "speckle"))
        driver = SimpleNamespace(acquire=Mock(return_value=Capture("AIN3", spectrum)))
        self.step(position=2)
        before = self.writes.copy()
        for policy, output in (("RET_ALARM", "RET"), ("PASS_BY_SEV", "OK")):
            params = V34Params(speckle_retry_fail_policy=policy)
            cancel = self.cancels[-1]
            with patch.object(cancel, "wait", return_value=False):
                self.jobs[-1].set_result(measure(driver, SETTINGS["algorithm_v34"], cancel,
                                                monotonic() + 8.5, params=params))
            start = 3 if output == "RET" else 10
            self.step(position=2, time=start)
            row = self.repo.rows(limit=1)[0]
            metrics = json.loads(row["metrics"])
            self.assertEqual(row["output"], output)
            self.assertEqual(row["attempts"], 2)
            self.assertEqual(metrics["result_category"], "measurement_error")
            self.assertEqual(metrics["production_profile"], params.revision())
            self.assertEqual(V34Params(**json.loads(metrics["production_settings"])), params)
            if output == "RET":
                self.assertEqual(self.writes, before)
                self.assertEqual(self.repo.open_batch(101).pending, 2)
                self.step(position=2, time=4)
            else:
                self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 4), ("pc_command_word", PC_DONE)])
                self.assertIn("高散斑放行", metrics["result_reason"])
                self.assertEqual(self.repo.shift_stats()[-1]["speckle_pass"], 1)

    def test_restart_with_plc_one_position_ahead_sends_no_commands(self):
        self.step(position=1)
        self.auto = Automation(self.io, SETTINGS["plc_fins"], self.submit, self.report, self.records)
        before = self.writes.copy()
        self.step(position=2, time=6)
        self.assertEqual(before, self.writes)
        self.assertIn("等待原点位 1", self.auto.note)
        self.step(position=1, time=7)
        self.assertEqual(self.writes[-1], ("pc_command_word", PC_START))

    def test_confirmed_resume_at_next_position_preserves_results_and_records_interruption(self):
        self.step(position=4)
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(position=4, time=3)
        self.step(position=5, time=4)
        before_stop = len(self.writes)
        self.auto.tick(self.plc, None, True, 4.1)
        self.assertEqual(self.writes[before_stop:], [("pc_command_word", PC_STOP)])
        self.assertTrue(self.cancels[-1].is_set())
        self.jobs[-1].set_result(Outcome("OK", 1))
        saved = self.repo.open_batch(101)
        self.assertEqual(saved.pending, 5)

        self.setup = replace(self.setup, confirmed_interruption=(saved.id, 5))
        before_resume = self.writes.copy()
        self.step(tray=102, position=6, time=5)
        self.step(position=7, time=5.5)
        self.step(position=6, time=6)
        self.step(position=6, status=0, time=6.5)
        self.step(position=6, time=7)
        self.step(position=6, time=7.9)
        self.assertEqual(self.writes, before_resume)
        self.assertEqual(self.repo.open_batch(101), saved)

        self.step(position=6, time=8)
        self.assertEqual(self.auto.running.position, 6)
        self.assertEqual(self.writes[len(before_resume):], [("pc_command_word", 0),
                         ("spectrum_ok_word", 1 << 4), ("pc_command_word", PC_START)])
        saved = self.repo.open_batch(101)
        self.assertEqual((saved.pending, saved.interrupted, saved.results), (6, (5,), {4: "OK"}))
        self.assertEqual([row["position"] for row in self.repo.rows()], [4])

        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(position=6, time=11)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", (1 << 4) | (1 << 6)),
                                          ("pc_command_word", PC_DONE)])
        self.step(position=6, status=PLC_COMPLETE, time=12)
        summary = self.auto.saved_path.read_text(encoding="utf-8-sig")
        self.assertIn('跑合跳过位置,"1,2,3,7,8,9,10",中断未测数量,1,中断未测位置,5', summary)

    def test_confirmed_resume_cannot_apply_to_new_tray_binding(self):
        self.step(position=5)
        batch = self.repo.open_batch(101)
        self.auto.tick(self.plc, None, True, 0.1)
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.bind_tray("new", datetime.now().astimezone() + timedelta(minutes=2))
        self.setup = replace(self.setup, confirmed_interruption=(batch.id, 5))
        before = self.writes.copy()
        self.step(position=6, time=2)
        self.step(position=6, time=3)
        self.assertEqual(self.writes, before)
        self.assertEqual(self.repo.open_batch(101), batch)
        self.assertIn("有新跑合批次", self.auto.note)

    def test_reused_tray_waits_for_new_binding_then_tests_plc_position_one(self):
        now = datetime.now().astimezone()
        self.bind_tray("old", now - timedelta(minutes=2))
        self.step(position=2)
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(position=2, time=3)
        self.step(position=5, time=4)
        old = self.repo.open_batch(101)
        self.assertEqual((old.pending, old.results), (5, {2: "OK"}))
        self.assertEqual(self.repo.mapping_cycle(old.id), "old")

        self.auto = Automation(self.io, SETTINGS["plc_fins"], self.submit, self.report, self.records)
        before = self.writes.copy()
        self.step(time=5)
        self.assertEqual(self.writes, before)
        self.assertIn("等待新批次跑合绑定", self.auto.note)
        self.assertEqual(self.repo.open_batch(101).id, old.id)

        self.bind_tray("delayed", now - timedelta(minutes=1))
        self.step(time=5.5)
        self.assertEqual(self.writes, before)
        self.bind_tray("new", now + timedelta(minutes=2))
        self.step(time=6)
        fresh = self.repo.open_batch(101)
        self.assertNotEqual(fresh.id, old.id)
        self.assertEqual(self.repo.mapping_cycle(fresh.id), "new")
        self.assertEqual((fresh.pending, fresh.results), (1, {}))
        self.assertEqual(self.writes[len(before):], [("pc_command_word", 0),
                         ("spectrum_ok_word", 0), ("pc_command_word", PC_START)])
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(time=9)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 1 << 1), ("pc_command_word", PC_DONE)])
        self.assertEqual(self.repo.rows(batch_id=fresh.id)[0]["serial"], "new-SN1")
        self.assertEqual(self.repo.rows(batch_id=old.id)[0]["serial"], "old-SN2")

    def test_between_trays_old_point_one_result_never_released_with_a_later_checkpoint(self):
        now = datetime.now().astimezone()
        self.bind_tray("old", now - timedelta(minutes=2))
        old = self.repo.begin_batch(101, "C68", "张工", mapping_cycle="old")
        for position in (1, 5):
            self.repo.begin_position(old.id, position)
            self.records.save(RunIdentity(tray="101", position=position, batch_id=old.id),
                              Outcome("OK", 1), archive=False)
        self.auto.armed = True  # Waiting for the next tray after a completed one.
        self.step(time=5)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.jobs, [])
        self.bind_tray("new", now + timedelta(minutes=2))
        self.step(time=6)
        self.assertEqual(self.writes, [("spectrum_ok_word", 0), ("pc_command_word", PC_START)])
        self.assertEqual(self.auto.running.position, 1)
        self.assertEqual(self.repo.open_batch(101).results, {})

    def test_reused_tray_waits_until_cancelled_capture_exits(self):
        now = datetime.now().astimezone()
        self.bind_tray("old", now - timedelta(minutes=2))
        self.step(position=5)
        old = self.repo.open_batch(101)
        before = self.writes.copy()
        self.bind_tray("new", now + timedelta(minutes=2))
        self.step(time=1)
        self.assertTrue(self.cancels[-1].is_set())
        self.step(time=2)
        self.assertEqual(self.writes, before)
        self.assertEqual(self.repo.open_batch(101).id, old.id)
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(time=3)
        self.assertEqual(self.writes[len(before):], [("pc_command_word", 0),
                         ("spectrum_ok_word", 0), ("pc_command_word", PC_START)])
        self.assertEqual(self.auto.running.position, 1)
        self.assertEqual(self.repo.rows(batch_id=old.id), [])

    def test_timeout_and_position_change_cannot_release_previous_result(self):
        for position, time in ((2, 1), (1, 8.5)):
            with self.subTest(position=position, time=time):
                self.setUp()
                self.step()
                before = self.writes.copy()
                self.jobs[-1].set_result(Outcome("OK", 1))
                self.step(position=position, time=time)
                self.assertEqual(self.writes, before)
                self.assertTrue(self.cancels[0].is_set())
                self.assertEqual(self.repo.open_batch(101).pending, 1)
                self.assertEqual(self.repo.rows(), [])

    def test_restart_reasserts_durable_result_without_reacquiring(self):
        self.step(position=2)
        self.jobs[-1].set_result(Outcome("OK", 1))
        self.step(position=2, time=3)
        self.auto = Automation(self.io, SETTINGS["plc_fins"], self.submit, self.report, self.records)
        self.step(position=2, time=4)
        self.assertEqual(self.writes[-2:], [("spectrum_ok_word", 4), ("pc_command_word", PC_DONE)])
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(len(self.repo.rows()), 1)

    def test_emergency_waits_for_same_tray_and_stable_state(self):
        self.step(position=2)
        self.step(status=PLC_EMERGENCY, position=2, time=1)
        self.assertTrue(self.auto.paused)
        self.assertTrue(self.cancels[0].is_set())
        self.jobs[0].set_result(Outcome("OK", 1))
        self.step(position=2, tray=102, time=3)
        self.step(position=2, time=4)
        self.step(position=2, time=4.9)
        self.assertEqual(len(self.jobs), 1)
        self.step(position=2, time=5)
        self.assertEqual(len(self.jobs), 2)
        self.assertFalse(self.auto.paused)
        self.assertEqual(self.repo.rows(), [])

    def test_archive_failure_never_asserts_done(self):
        self.setup = AutoSetup("C68", "张工", True)
        self.step()
        spectrum = read_spectrum(materialize(self.repo.path.parent, "clean"))
        capture = Capture("AIN3", spectrum, np.zeros(300_000))
        self.jobs[-1].set_result(Outcome("OK", 1, capture))
        with patch("src.storage.sqlite_repo.write_compact_spectrum_csv", side_effect=OSError("磁盘已满")):
            self.step(time=3)
        self.assertEqual(self.writes[-1], ("pc_command_word", PC_START))
        self.assertNotIn(("pc_command_word", PC_DONE), self.writes)
        self.assertEqual(self.repo.open_batch(101).pending, 1)
        self.assertIn("磁盘已满", self.auto.note)
        self.assertEqual(self.repo.rows(), [])
        self.assertEqual(list(self.repo.sn_dir.rglob("*.csv")), [])


class FinsTransportTest(unittest.TestCase):
    def test_legacy_addresses_on_local_udp_socket(self):
        requests = []
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as local:
            local.bind(("127.0.0.1", 0))
            local.settimeout(2)
            config = dict(SETTINGS["plc_fins"], host="127.0.0.1", port=local.getsockname()[1])
            config["addresses"] = {key: value for key, value in config["addresses"].items()
                                   if key != "motor_half_rpm"}
            memory = {3008: 123, 3501: PLC_READY, 3504: 99, 3508: 3, 3509: 9017}

            def server():
                for _ in range(4):
                    frame, peer = local.recvfrom(128)
                    address = int.from_bytes(frame[13:15], "big")
                    count = int.from_bytes(frame[16:18], "big")
                    requests.append((frame[4], frame[7], frame[11], frame[12], address, frame[18:]))
                    payload = b""
                    if frame[11] == 1:
                        payload = b"".join(memory.get(i, 0).to_bytes(2, "big")
                                           for i in range(address, address + count))
                    local.sendto(frame[:12] + bytes(2) + payload, peer)

            thread = Thread(target=server, daemon=True)
            thread.start()
            with FinsUdpClient.from_config(config) as client:
                legacy = LegacyFins(client, config)
                state = legacy.read()
                self.assertEqual(state, PlcState(123, PLC_READY, 3, 99, 9017))
                self.assertEqual(state.rpm, 18034)
                legacy.write("spectrum_ok_word", 8)
                legacy.write("pc_command_word", PC_DONE)
            thread.join(timeout=2)
        self.assertEqual(requests, [(7, 10, 1, 0x82, 3008, b""), (7, 10, 1, 0x82, 3501, b""),
                                    (7, 10, 2, 0x82, 3505, b"\x00\x08"),
                                    (7, 10, 2, 0x82, 3500, b"\x00\x04")])


class LiveWindowTest(unittest.TestCase):
    def test_focus_uses_t7_exclusively_and_never_creates_a_record(self):
        from contextlib import contextmanager
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from src.ui.main_window import MainWindow
        from src.workers.live_station import LiveStation

        app = QApplication.instance() or QApplication([])
        commands = []
        stopped = Event()

        class Plc:
            def read_words(self, area, address, count):
                registers = {3008: 33, 3501: PLC_READY, 3504: 1, 3508: 4}
                return [registers.get(i, 0) for i in range(address, address + count)]

            def write_words(self, area, address, values):
                commands.append(address)

            def close(self):
                pass

        class Driver:
            def __init__(self, daq, calibration):
                self.calibration = calibration

            def probe(self):
                return "T7 test"

            def acquire(self, **_):
                return Capture("LabJack test", speckle, calibration=self.calibration)

            @contextmanager
            def stream(self, *, cancel, on_samples):
                def windows():
                    volts = np.zeros(300_000)
                    on_samples(volts)
                    yield Capture("LabJack test", sample, volts, self.calibration)
                    cancel.wait(4)
                try:
                    yield windows()
                finally:
                    stopped.set()

        def factory(config, daq, calibration, records, parent):
            return LiveStation(config, daq, calibration, records, parent,
                               client_factory=lambda _: Plc(), driver_factory=Driver)

        with TemporaryDirectory() as folder:
            sample = read_spectrum(materialize(folder, "clean"))
            speckle = read_spectrum(materialize(folder, "speckle"))
            window = MainWindow(ROOT, SETTINGS, Path(folder) / "test.db", live_factory=factory)
            window.experiment_path = Path(folder) / "v34_params.json"
            readings = []
            states = []
            loop = QEventLoop()
            deadline = QTimer(singleShot=True)
            deadline.timeout.connect(loop.quit)

            def ready(state):
                if state.device_ready and state.plc and not states:
                    window.open_focus()
                    window.focus_dialog.start.click()
                    states.append((window.focus_active, window.automatic.isEnabled(),
                                   window.live.set_armed(AutoSetup("C68", "", True))))

            def report(fm, fh):
                readings.append((fm, fh, window.focus_dialog.location.text()))
                window.focus_dialog.close()

            window.live.updated.connect(ready)
            window.live.focus_reading.connect(report)
            window.live.focus_stopped.connect(loop.quit)
            deadline.start(5000)
            try:
                with patch.dict(os.environ, {"SPECTRUM_ENGINEERING_PASSWORD": "fixture-password"}), \
                        patch("src.ui.main_window.QInputDialog.getText", return_value=("admin", True)) as prompt, \
                        patch("src.ui.main_window.QMessageBox.warning"), \
                        patch("src.ui.main_window.QMessageBox.information"), \
                        patch("src.ui.main_window.QMessageBox.question",
                              return_value=QMessageBox.StandardButton.Yes) as confirm:
                    loop.exec()
                    prompt.assert_not_called()
                    trial = ExperimentProfile(enabled=True,
                                              params=V34Params(fh_comp_k=.15, speckle_retry_fail_policy="PASS_BY_SEV"))
                    with patch.dict(os.environ, {"SPECTRUM_ENGINEERING_PASSWORD": ""}):
                        window.cal_path = Path(folder) / "calibration.json"
                        window.settings_button.click()
                        self.assertTrue(window.eng.tabs.isTabVisible(window.calibration_tab))
                        self.assertEqual(window.eng.tabs.currentIndex(), window.calibration_tab)
                        self.assertFalse(window.engineering_unlocked)
                        self.assertTrue(window.eng.save_calibration_button.isEnabled())
                        window.eng.gain.setValue(1.125)
                        window.eng.save_calibration_button.click()
                        self.assertEqual(json.loads(window.cal_path.read_text())["calibration_gain"], 1.125)
                        self.assertEqual(window.live.calibration.calibration_gain, 1.125)
                        window.manual_active = True
                        window.update_controls()
                        self.assertFalse(window.eng.save_calibration_button.isEnabled())
                        window.save_experiment_profile(trial)
                        window.manual_active = False
                        window.update_controls()
                    self.assertFalse(window.experiment_path.exists())
                    prompt.assert_not_called()
                    window.save_experiment_profile(trial)
                    self.assertFalse(window.experiment_path.exists())
                    prompt.return_value = ("fixture-password", True)
                    window.save_experiment_profile(trial)
                    self.assertEqual(ExperimentProfile.load(window.experiment_path), trial)
                    self.assertEqual(window.live.records.experiment.production_params, FROZEN_V34)
                    window.manual_active = True
                    window.activate_production_profile(trial)
                    window.manual_active = False
                    confirm.assert_not_called()
                    window.activate_production_profile(trial)
                    self.assertEqual(window.live.records.experiment.production_params, trial.params)
                    self.assertEqual(ExperimentProfile.load(window.experiment_path).production_params, trial.params)
                    outcome = window.live.measure(Event(), monotonic() + 8.5)
                    self.assertEqual((outcome.output, outcome.params), ("OK", trial.params))
                    window.save_experiment_profile(ExperimentProfile())
                    self.assertEqual(window.live.records.experiment.production_params, trial.params)
                    panel = window.experiment_panel
                    panel.values["fh_comp_k"].setValue(.125)
                    panel.gain_preset.click()
                    self.assertEqual(window.live.records.experiment.production_params, trial.params)
                    self.assertEqual([panel.values[key].value() for key in ("fm_norm_min", "fh_norm_min", "fu_norm_min",
                                                                           "fm_loss_hard", "fh_comp_k")],
                                     [3.0, 8.0, 8.0, .20, .125])
                    self.assertTrue(panel.prioritize_speed.isChecked())
                    self.assertEqual(panel.policy.currentData(), "PASS_BY_SEV")
                    panel.request_save(panel.activate_requested)
                    profile = ExperimentProfile.load(window.experiment_path)
                    self.assertEqual(profile.production_params, window.live.records.experiment.production_params)
                    self.assertEqual(profile.production_params.fm_norm_min, 3.0)
                    self.assertEqual(profile.production_params.fh_norm_min, 8.0)
                    self.assertEqual(profile.production_params.fu_norm_min, 8.0)
                    self.assertTrue(profile.production_params.prioritize_speed_over_soft_loss)
                    panel.reset.click()
                    self.assertEqual(ExperimentProfile.load(window.experiment_path), ExperimentProfile())
                    self.assertEqual(panel.values["fm_norm_min"].value(), 0.0)
                    self.assertFalse(panel.prioritize_speed.isChecked())
                    self.assertEqual(window.live.measure(Event(), monotonic() + 8.5).output, "NG")
                    window.toggle_engineering(False)
                    self.assertFalse(window.engineering_unlocked)
                    with patch.dict(os.environ):
                        os.environ.pop("SPECTRUM_ENGINEERING_PASSWORD", None)
                        prompt.return_value = ("admin", True)
                        window.toggle_engineering(True)
                        panel.unlock.click()
                        self.assertTrue(window.engineering_unlocked)
                        self.assertTrue(panel.gain_preset.isEnabled())
                self.assertEqual(states, [(True, False, False)])
                self.assertEqual(readings, [(0.0, 0.0, "托盘 33 · 点位 4")])
                self.assertTrue(stopped.is_set())
                self.assertFalse(window.focus_active)
                self.assertTrue(window.automatic.isEnabled())
                self.assertEqual(window.repo.rows(), [])
                self.assertTrue(all(address == 3503 for address in commands))
            finally:
                window.close()
                self.assertTrue(window.live.wait(4000))
                app.processEvents()

    def test_live_operator_workflow_and_archive(self):
        from copy import deepcopy
        from tempfile import TemporaryDirectory
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtWidgets import QApplication
        from src.ui.main_window import MainWindow
        from src.workers.live_station import LiveStation

        app = QApplication.instance() or QApplication([])
        cfg = deepcopy(SETTINGS)
        memory = {3008: 108, 3501: PLC_READY, 3504: 1, 3508: 4, 3509: 500}
        traffic = []

        class Plc:
            def read_words(self, area, address, count):
                return [memory.get(i, 0) for i in range(address, address + count)]

            def write_words(self, area, address, values):
                traffic.append((address, values[0]))

            def close(self):
                pass

        class Driver:
            def __init__(self, daq, calibration):
                assert daq["ain_channel"] == 3
                assert calibration.scale() == 83018
                self.calibration = calibration

            def probe(self):
                return "T7 测试设备 · USB · AIN3"

            def acquire(self, **kwargs):
                kwargs["on_samples"](np.zeros(20_000))
                memory[3509] = 8997
                return Capture("LabJack T7 AIN3", spectrum, np.zeros(300_000), self.calibration)

        def factory(config, daq, calibration, records, parent):
            return LiveStation(config, daq, calibration, records, parent,
                               client_factory=lambda _: Plc(), driver_factory=Driver)

        with TemporaryDirectory() as folder:
            spectrum = read_spectrum(materialize(folder, "clean"))
            cfg["storage"]["export_dir"] = str(Path(folder) / "exports")
            window = MainWindow(ROOT, cfg, Path(folder) / "test.db", live_factory=factory)
            window.show()
            app.processEvents()
            self.assertEqual(window.eng.wave.viewRange()[0], [0.0, 3.0])
            self.assertEqual(window.eng.fft.viewRange()[0], [0.0, 25600.0])
            initial_chart_height = window.eng.wave.height()
            window.resize(1440, 900)
            app.processEvents()
            self.assertGreater(window.eng.wave.height(), initial_chart_height + 30)
            self.assertGreaterEqual(window.eng.fft.height(), 140)
            self.assertGreater(window.prod.log.height(), 150)
            loop = QEventLoop()
            deadline = QTimer(singleShot=True)
            deadline.timeout.connect(loop.quit)
            window.live.updated.connect(
                lambda state: window.automatic.click()
                if state.device_ready and window.live.auto_setup is None and not state.armed else None)
            window.live.completed.connect(lambda *_: loop.quit())
            deadline.start(4000)
            try:
                loop.exec()
                rows = window.repo.rows()
                assert len(rows) == 1, traffic
                self.assertIn("托盘 108 / 点位 4", rows[0]["source"])
                self.assertEqual(rows[0]["output"], "OK")
                self.assertEqual(json.loads(rows[0]["metrics"])["PLC_RPM"], 17994)
                self.assertIn("17,994 RPM", window.prod.metrics.text())
                self.assertIn("缺少产品 SN，文件按无SN归档", rows[0]["detail"])
                index = traffic.index((3505, 1 << 4))
                self.assertEqual(traffic[index + 1], (3500, PC_DONE))
                saved = window.repo.capture(rows[0])
                self.assertEqual(saved.archived_waveform.time.shape, (300,))
                window.records.diagnostics.jobs.join()
                with np.load(window.records.diagnostics.short_path(rows[0]), allow_pickle=False) as short:
                    self.assertEqual(short["volts"].shape, (18_000,))
                self.assertTrue(window.records.diagnostics.full_bundle(rows[0]).is_dir())
                self.assertEqual(window.eng.last[0].voltage.shape, (300_000,))
                self.assertEqual(window.eng.last[0].calibration.scale(), 83018)
                self.assertTrue(window.repo.spectrum_path(rows[0]).name.startswith("无SN_"))
                self.assertTrue(window.repo.spectrum_path(rows[0]).is_file())
                self.assertTrue(window.archive_spectrum.isChecked())
                chart_height, records_height = window.splitter.sizes()
                self.assertGreaterEqual(chart_height / (chart_height + records_height), 0.48)
                self.assertGreater(records_height / (chart_height + records_height), 0.4)
                self.assertTrue(window.eng.fft.isVisible())
                self.assertTrue(window.prod.log.isVisible())
                window.playback(rows[0])
                self.assertEqual(window.eng.wave.listDataItems()[0].xData.size, 300)
                self.assertIn("10 ms / 点", window.eng.stats.text())
                self.assertFalse(window.eng.zoom.isEnabled())
                self.assertEqual(window.eng.capture_metrics["Sev_34"], json.loads(rows[0]["metrics"])["Sev_34"])
            finally:
                window.close()
                self.assertTrue(window.live.wait(4000))
                app.processEvents()


    def test_manual_windows_with_plc_offline(self):
        from contextlib import contextmanager
        from copy import deepcopy
        from tempfile import TemporaryDirectory
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtWidgets import QApplication
        from src.ui.main_window import MainWindow
        from src.workers.live_station import LiveStation

        app = QApplication.instance() or QApplication([])
        cfg = deepcopy(SETTINGS)
        commands = []
        disconnected = Event()
        disconnected.set()
        stream_stopped = Event()

        class Plc:
            def read_words(self, area, address, count):
                if disconnected.is_set():
                    raise TimeoutError("test PLC timeout")
                memory = {3008: 101, 3501: PLC_READY, 3504: 1, 3508: 1}
                return [memory.get(i, 0) for i in range(address, address + count)]

            def write_words(self, area, address, values):
                commands.append(address)

            def close(self):
                pass

        class Driver:
            def __init__(self, daq, calibration):
                self.calibration = calibration

            def probe(self):
                return "T7 test"

            @contextmanager
            def stream(self, *, cancel, on_samples):
                def windows():
                    while not cancel.wait(0.2):
                        on_samples(np.zeros(20_000))
                        yield Capture("LabJack T7 AIN3", spectrum, np.zeros(300_000), self.calibration)
                try:
                    yield windows()
                finally:
                    stream_stopped.set()

        def factory(config, daq, calibration, records, parent):
            return LiveStation(config, daq, calibration, records, parent,
                               client_factory=lambda _: Plc(), driver_factory=Driver)

        with TemporaryDirectory() as folder:
            spectrum = read_spectrum(materialize(folder, "clean"))
            cfg["storage"]["export_dir"] = str(Path(folder) / "exports")
            window = MainWindow(ROOT, cfg, Path(folder) / "test.db", live_factory=factory)
            window.show()
            window.tray_input.setText("T-2")
            window.serial_input.setText("S-1")
            loop = QEventLoop()
            deadline = QTimer(singleShot=True)
            deadline.timeout.connect(loop.quit)
            seen = []
            started = []
            def start(state):
                if state.device_ready and not started:
                    started.append(window.manual_button.isEnabled() and state.plc is None)
                    window.manual_button.click()
            def capture(*_):
                seen.append((window.manual_button.text(), window.automatic.isEnabled()))
                if len(seen) == 1:
                    disconnected.clear()
                if len(seen) == 2:
                    window.manual_button.click()

            window.live.updated.connect(start)
            window.live.manual_captured.connect(capture)
            window.live.manual_stopped.connect(loop.quit)
            deadline.start(4000)
            try:
                loop.exec()
                self.assertEqual(started, [True])
                self.assertEqual(seen, [("停止采集", False)] * 2)
                self.assertTrue(stream_stopped.is_set())
                self.assertEqual(window.manual_button.text(), "手动采集")
                rows = window.repo.rows()
                self.assertEqual(len(rows), 2)
                self.assertEqual([(row["mode"], row["tray"], row["serial"]) for row in rows],
                                 [("manual", "T-2", "S-1")] * 2)
                expected = {f"{row['file_prefix']}_{part}.csv" for row in rows
                            for part in ("测试数据", "原始时域", "原始FFT")}
                self.assertEqual(len(expected), 6)
                self.assertEqual({path.relative_to(window.repo.sn_dir).as_posix()
                                  for path in window.repo.sn_dir.rglob("S-1_*.csv")}, expected)
                latest, first = rows
                latest_prefix = Path(latest["file_prefix"]).name
                with patch.object(window, "save_csv") as save_csv:
                    window.export_spectrum()
                    window.save_records()
                    self.assertEqual([call.args[1] for call in save_csv.call_args_list],
                                     [f"{latest_prefix}_导出频谱.csv", f"{latest_prefix}_检测记录.csv"])
                    window.export_snapshot()
                    export = Path(folder) / save_csv.call_args.args[1]
                    save_csv.call_args.args[2](export)
                    with export.open(encoding="utf-8-sig", newline="") as stream:
                        next(stream)  # Source metadata precedes the CSV header.
                        exported = list(csv.DictReader(stream))
                    points = [float(item["time_s"]) for item in exported if item["time_s"]]
                    np.testing.assert_allclose(points, np.arange(300) / 100)
                    self.assertEqual(len(exported), 25_600)
                    self.assertEqual(exported[-1]["frequency_hz"], "25599")
                    window.records.diagnostics.jobs.join()
                    self.assertTrue(window.records.diagnostics.short_path(first).is_file())
                    self.assertTrue(window.records.diagnostics.short_path(latest).is_file())
                    self.assertIsNone(window.records.diagnostics.full_bundle(first))
                    window.playback(first)
                    window.export_snapshot()
                    first_prefix = Path(first["file_prefix"]).name
                    self.assertEqual(save_csv.call_args.args[1], f"{first_prefix}_导出波形频谱.csv")
                dialogs = []
                with patch("src.ui.main_window.DiagnosticDialog.exec", lambda dialog: dialogs.append(dialog)):
                    window.diagnostic_button.click()
                self.assertEqual(len(dialogs), 1)
                self.assertEqual(len(dialogs[0].plot.listDataItems()[0].yData), 18_000)
                self.assertIn("180 ms", dialogs[0].note.text())
                with patch("src.ui.main_window.QDesktopServices.openUrl", return_value=True) as open_url:
                    window.open_archive()
                    self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()),
                                     (window.repo.sn_dir / Path(first["file_prefix"]).parent).resolve())
                self.assertIn("本地归档", window.process_log.toPlainText())
                self.assertEqual(window.repo.shift_stats()[0], 0)
                self.assertTrue(all(address == 3503 for address in commands))
            finally:
                window.close()
                self.assertTrue(window.live.wait(4000))
                app.processEvents()
