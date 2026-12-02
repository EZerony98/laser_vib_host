"""Deterministic input definition shared with the independent C# reference run."""
from pathlib import Path

# Integer floor, FH floor, 1X peak, extra fractional or duplicate rows.
CASES = {
    "clean": (0.85, 2, 35, []),
    "loss": (0.34, 2, 300, []),
    "weak_return": (0.85, 2, 19.9, []),
    "defocus": (3, 100, 70, []),
    "off_speed": (3, 6, 4.9, [(280, 60), (608, 20)]),
    "warning": (3, 6, 30, [(14770.333, 26)]),
    "speckle": (3, 26, 30, [(3260.333, 24)]),
    "odd": (1.25, 4, 60, [(1935.333, 40), (2135, 41), (3550, 31)]),
    "mid": (2.5, 5, 60, [(6650, 36.5), (8450.333, 50), (9600, 10000)]),
    "high_a": (3, 4, 60, [(10513, 63), (11600, 52), (13050, 53)]),
    "high_b": (4, 10, 60, [(14770, 61), (16460, 83)]),
    "ultra": (2, 6, 60, [(18840, 155), (19200, 3333), (20290.333, 115),
                          (20450, 88), (24570, 147), (21899, 999)]),
    "comb": (3, 8, 60, [(10720, 87), (11414, 82), (12122, 88), (12760, 92)]),
    "mixed": (2, 4, 22, [(1905, 50), (2168, 40), (3320, 75), (3320, 6),
                          (8160, 85), (10864, 95), (14790.333, 70), (20451, 120),
                          (24313, 70), (20674, 9999), (19100, 9999)]),
}


def materialize(directory, name):
    floor, high, shaft, extra = CASES[name]
    path = Path(directory) / f"spectrum_{name}.csv"
    with path.open("w", encoding="ascii") as out:
        out.write("frequency_hz,asd\n")
        for f in range(25600):
            level = high if 10500 <= f < 16500 else floor
            if name == "mixed":
                level += ((f * 11) % 19) * 0.31
            out.write(f"{f},{shaft if f == 300 else level:.6f}\n")
        for f, a in extra:
            out.write(f"{f},{a}\n")
    return path
