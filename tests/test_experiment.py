import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.eval_npz_antispeckle import METHODS, replay, summarize
from scripts.eval_v34_trials import compare
from src.algo.antispeckle import despeckle_mad, envelope_metrics
from src.algo.fft_asd import SAMPLE_RATE, SAMPLES, Calibration, from_voltage
from src.algo.spectrum_csv import read_spectrum
from src.algo.v34_engine import Zone, evaluate, spectral_floors
from src.algo.v34_params import ExperimentProfile, FROZEN_V34, V34Params
from src.daq.base_driver import Capture
from src.plc.decisions import disposition, recorded_category
from src.plc.fins_automation import Outcome
from src.storage.sqlite_repo import Repository, RunIdentity
from src.storage.station_records import StationRecords
from src.storage.traceability import result_payload
from src.workers.live_station import FocusBuffer
from tests.fixtures.spectra import materialize


class ExperimentTest(unittest.TestCase):
    def test_profile_roundtrip_revision_and_cross_field_validation(self):
        base = ExperimentProfile()
        profile = ExperimentProfile(
            enabled=True, params=V34Params(fh_comp_k=0.15, fm_norm_min=3.0, fh_norm_min=8.0,
                                           fu_norm_min=8.0, prioritize_speed_over_soft_loss=True))
        self.assertFalse(base.enable_despeckle)
        self.assertEqual(base.params.speckle_retry_fail_policy, "PASS_BY_SEV")
        self.assertEqual(base.production_params.speckle_retry_fail_policy, "FORCE_NG")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "v34_params.json"
            self.assertEqual(ExperimentProfile.load(path), base)
            path.write_text(profile.snapshot())
            restored = ExperimentProfile.load(path)
            path.write_text(profile.trial_snapshot())
            self.assertEqual(ExperimentProfile.load(path).production_params, FROZEN_V34)
            legacy = json.loads(base.snapshot())
            for key in ("fm_norm_min", "fh_norm_min", "fu_norm_min", "prioritize_speed_over_soft_loss"):
                del legacy["params"][key]
                del legacy["production_params"][key]
            path.write_text(json.dumps(legacy))
            self.assertEqual(ExperimentProfile.load(path), base)
        self.assertEqual(restored, profile)
        self.assertEqual(restored.revision(), profile.revision())
        self.assertNotEqual(restored.revision(), base.revision())
        with self.assertRaises(ValueError):
            V34Params(sev_ng_threshold=.8, sev_warn_threshold=.9)
        with self.assertRaises(ValueError):
            V34Params(rule_enabled=(False,) * 6)

    def test_trial_rules_compensation_and_speckle_policies(self):
        with TemporaryDirectory() as tmp:
            spectrum = read_spectrum(materialize(tmp, "speckle"))
        baseline = evaluate(spectrum)
        self.assertEqual(baseline.zone, Zone.SPECKLE)
        self.assertEqual(recorded_category("NG", baseline.metrics()), "measurement_error")
        for policy, expected in (("FORCE_NG", "NG"), ("PASS_BY_SEV", "OK"), ("RET_ALARM", "RET")):
            settings = V34Params(speckle_retry_fail_policy=policy)
            self.assertEqual(disposition(baseline, 2, settings)[0], expected)
            self.assertEqual(disposition(baseline, 1, settings)[0], "RET")
        settings = V34Params(fh_comp_k=.15, rule_scale=(1, 2, 1, 1, 1, 1),
                             rule_enabled=(True, True, False, True, True, True))
        adjusted = evaluate(spectrum, settings)
        multiplier = 1 + .15 * ((baseline.fh - 20) / 40)
        self.assertEqual(adjusted.rules[0], baseline.rules[0])
        self.assertAlmostEqual(adjusted.rules[1], baseline.rules[1] * multiplier * 2)
        self.assertEqual(adjusted.rules[2], 0)
        np.testing.assert_allclose(adjusted.rules[3:], np.asarray(baseline.rules[3:]) * multiplier)

    def test_despeckling_preserves_wider_runs(self):
        signal = np.zeros(200)
        signal[12:15] = 10
        signal[80:100] = 20
        signal[-1] = 30
        cleaned, count = despeckle_mad(signal)
        self.assertEqual(count, 3)
        np.testing.assert_array_equal(cleaned[12:15], 0)
        np.testing.assert_array_equal(cleaned[80:100], 20)
        self.assertEqual(cleaned[-1], 30)
        self.assertEqual(signal[12], 10)

    def test_envelope_finds_injected_bearing_modulation(self):
        time = np.arange(SAMPLES) / SAMPLE_RATE
        rng = np.random.default_rng(81)
        signal = (1 + .3 * np.sin(2*np.pi*954.1*time)) * np.sin(2*np.pi*11_000*time)
        signal += rng.normal(scale=.2, size=SAMPLES)
        result = envelope_metrics(signal, 300.18)
        self.assertGreater(result["Env_BPFO"], 2 * max(result["Env_BPFI"], result["Env_BSF"]))
        self.assertEqual(result["Env_Max"], result["Env_BPFO"])

    def test_offline_replay_compares_existing_npz_with_truth(self):
        time = np.arange(SAMPLES) / SAMPLE_RATE
        signal = 0.1 * np.sin(2 * np.pi * 300 * time)
        signal += np.random.default_rng(7).normal(scale=.002, size=SAMPLES)
        signal[1000:1003] += 2
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.npz"
            np.savez_compressed(path, volts=signal.astype(np.float32), sn="SN1",
                                calibration='{"calibration_gain":1.2}', attempts=2)
            row = replay(path, None, 1, None)
            self.assertEqual(row["采集次数"], 2)
            self.assertEqual(row["替换采样点数"], 3)
            self.assertGreater(row["FH原始"], row["FH去毛刺"])
            self.assertEqual(row[METHODS[-1]], "")
            summary = list(summarize([row], {"SN1": "OK"}, None))
            self.assertEqual([item["人工复核OK"] for item in summary], [1, 1, 1, 0])
            self.assertEqual(summary[2]["FH降幅中位数"], "0.00%")
            self.assertEqual(summary[3]["OK误报率"], "")
            rated = replay(path, None, 1, row["Env_Max"] / 2)
            self.assertEqual(rated[METHODS[-1]], "NG")
            self.assertEqual(list(summarize([rated], {"SN1": "NG"}, 1))[-1]["NG检出率"], "100.00%")

    def test_focus_rolls_fixed_length_and_uses_production_floors(self):
        tick, readings = [0.0], []
        calibration = Calibration()
        voltage = np.random.default_rng(18).normal(size=SAMPLES+20_000) * .001
        window = FocusBuffer(calibration, lambda fm, fh: readings.append((fm, fh)), clock=lambda: tick[0])
        window.append(voltage[:SAMPLES - 1])
        self.assertEqual(readings, [])
        window.append(voltage[SAMPLES - 1:SAMPLES])
        tick[0] += .2
        window.append(voltage[SAMPLES:])
        self.assertEqual(len(readings), 2)
        self.assertEqual(readings[0], spectral_floors(from_voltage(voltage[:SAMPLES], calibration))[:2])
        self.assertEqual(readings[1], spectral_floors(from_voltage(voltage[-SAMPLES:], calibration))[:2])

    def test_background_experiment_keeps_production_ng_and_compact_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = Repository(root / "live.db")
            records = StationRecords(repo, root, {"export_dir": "exports"})
            try:
                records.experiment = ExperimentProfile(enabled=True, enable_despeckle=True,
                    params=V34Params(speckle_retry_fail_policy="PASS_BY_SEV"))
                spec = read_spectrum(materialize(root, "speckle"))
                capture = Capture("测试", spec, np.zeros(SAMPLES), Calibration())
                _, _, run_id = records.save(RunIdentity(serial="SN001"),
                                             Outcome("NG", 2, capture, evaluate(spec)), archive=True)
                records.experiment_job.result(timeout=5)
                row = repo.run(run_id)
                metrics = json.loads(row["metrics"])
                self.assertEqual(row["output"], "NG")
                self.assertEqual(metrics["result_category"], "measurement_error")
                self.assertEqual(metrics["trial_result"], "OK")
                self.assertEqual(metrics["trial_status"], "完成")
                self.assertIn("Env_Max", metrics)
                self.assertEqual(metrics["frozen_result"], "NG")
                self.assertIn("fh015_result", metrics)
                product = {"tray_slot": 1, "tray_cycle_id": "cycle", "tray_id": "3", "product_sn": "SN001"}
                payload = result_payload(RunIdentity(serial="SN001"), product, Outcome("NG", 2), metrics, "ST")
                self.assertFalse(payload["spectrum_passed"])
                self.assertEqual(payload["spectrum_result_code"], "SPECTRUM_MEASUREMENT")
                self.assertEqual(repo.shift_stats()[-1]["measurement_error"], 1)
                self.assertEqual(len(repo.capture(row).archived_waveform.time), 300)
                self.assertEqual(list(root.rglob("*.npz")), [])
                report = repo.archive_path(row["file_prefix"], "测试数据")
                with report.open(encoding="utf-8-sig", newline="") as stream:
                    csv_row = next(csv.DictReader(stream))
                self.assertEqual((csv_row["判定"], csv_row["结果分类"], csv_row["trial_result"]),
                                 ("NG", "测量异常", "OK"))
            finally:
                records.close()

    def test_csv_comparison_uses_same_labelled_subset_per_candidate(self):
        records = [{"产品SN": "A", "试验参数版本": "v1", "判定": "NG", "trial_result": "OK"},
                   {"产品SN": "B", "试验参数版本": "v1", "判定": "OK", "trial_result": ""}]
        results = list(compare(records, [{"产品SN": sn, "复核结果": "OK"} for sn in ("A", "B")]))
        self.assertEqual([row[3] for row in results], [1, 1])
        self.assertEqual([row[6] for row in results], [1, 0])
        records[0]["Env_Max"] = "4.5"
        results = list(compare(records, [{"产品SN": "A", "复核结果": "OK"}], envelope_threshold=4))
        self.assertEqual(results[-1][2], "包络 ≥ 4")
        self.assertEqual(results[-1][6], 1)
