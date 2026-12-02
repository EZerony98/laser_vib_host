import pytest
from src.algo.v34_engine import Zone, classify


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
