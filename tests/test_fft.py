import unittest

import numpy as np

from src.algo.fft_asd import Calibration, SAMPLES, SAMPLE_RATE, from_voltage


class SpectralCalibrationTest(unittest.TestCase):
    def test_calibrated_tone_and_fractional_bin(self):
        time = np.arange(SAMPLES) / SAMPLE_RATE
        voltage = 4 + np.cos(2 * np.pi * (300 + 1 / 3) * time)
        for mode, scale in (("ACCELERATION", 9_806_650 / 100),
                            ("VELOCITY_LDV", 2 * np.pi * (300 + 1 / 3))):
            spectrum = from_voltage(voltage, Calibration(signal_mode=mode, fft_window="RECTANGULAR"))
            self.assertAlmostEqual(spectrum.asd_full[300] / scale, np.sqrt(1.5), places=5)
            self.assertLess(spectrum.asd_int[300] / scale, 1e-7)

    def test_hann_and_alternate_sensitivity(self):
        n = np.arange(SAMPLES)
        voltage = 0.2 + np.cos(2 * np.pi * 300 * n / SAMPLE_RATE)
        result = from_voltage(voltage, Calibration(sensitivity_v_per_m_s2=1000))
        w = np.hanning(SAMPLES)
        expected = w.sum() / np.sqrt(2 * SAMPLE_RATE * np.sum(w**2))
        self.assertAlmostEqual(result.asd_int[300], expected, places=6)
