import pytest
import numpy as np

from src.algo.fft_asd import BINS, Spectrum
from src.algo.v34_engine import Zone, classify, evaluate
from src.algo.v34_params import V34Params


@pytest.mark.parametrize("fm,fh,a,b,f,sev,expected", [
    (0.35, 4, 20, 0, 300, 0, Zone.OK),
    (0.35, 4, 19.99, 0, 300, 2, Zone.LOSS),
    (1, 4, 0, 19.99, 300, 2, Zone.SPEED),
    (2, 100, 0, 19, 300, 2, Zone.DEFOCUS),
    (100, 4, 20, 20, 300, 0, Zone.DEFOCUS),
    (1, 4, 4.99, 20, 315, 0, Zone.OK),
    (1, 4, 4.99, 20, 316, 0, Zone.SPEED),
    (1, 4, 5.00, 20, 316, 0, Zone.OK),
    (1, 26, 30, 0, 300, 0.70, Zone.SPECKLE),
    (1, 26, 30, 0, 300, 0.90, Zone.SPECKLE),
    (1, 25.99, 30, 0, 300, 0.90, Zone.WARNING),
    (1, 26, 30, 0, 300, 1.05, Zone.NG),
])
def test_gate_boundaries(fm, fh, a, b, f, sev, expected):
    assert classify(fm, fh, a, b, f, sev) == expected


def test_gain_normalization_floors_only_raise_the_divisors():
    def spectrum(fm, fh, fu):
        integer = np.ones(BINS)
        integer[4000:7000] = fm
        integer[10500:16500] = fh
        integer[17500:24500] = fu
        full = integer.copy()
        full[[6650, 10600, 19120]] = 100.0
        return Spectrum(integer, full)

    # Keep the Reg F term below the normalization term in the target windows.
    base = V34Params(sn_min_mid=20.0, sn_min_high=20.0)
    limited = V34Params(sn_min_mid=20.0, sn_min_high=20.0, fm_norm_min=3.0,
                        fh_norm_min=8.0, fu_norm_min=8.0)
    result = evaluate(spectrum(1.0, 3.0, 1.0), limited)
    assert (result.fm, result.fh, result.fu) == (1.0, 3.0, 1.0)
    assert result.rules[1] == pytest.approx(100.0 / 8.0 / 6.35)
    assert result.rules[2] == pytest.approx(100.0 / 13.0 / 4.2)
    assert result.rules[4] == pytest.approx(100.0 / 13.0 / 6.8)

    high_floor = spectrum(10.0, 20.0, 12.0)
    before, after = evaluate(high_floor, base), evaluate(high_floor, limited)
    assert after.metrics() == before.metrics()
    assert after.zone == before.zone


def test_clean_optics_speed_priority_preserves_hard_loss():
    params = V34Params(fm_loss_hard=0.20, prioritize_speed_over_soft_loss=True)
    assert classify(0.85, 5.0, 1.2, 1.5, 300, 0.0) == Zone.LOSS
    assert classify(0.85, 5.0, 1.2, 1.5, 300, 0.0, params) == Zone.SPEED
    assert classify(0.15, 5.0, 1.2, 1.5, 300, 0.0, params) == Zone.LOSS
    assert classify(0.85, 100.0, 1.2, 1.5, 300, 0.0, params) == Zone.DEFOCUS
