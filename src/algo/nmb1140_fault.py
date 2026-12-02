"""NMB-1140 第 2.1 节预紧工况标尺。分型评分待原始分型公式。"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


def markers(shaft_hz):
    ratio = shaft_hz / 300.18
    return {name: ratio * hz for name, hz in
            (("FTF", 119.26), ("BSF", 679.2), ("BPFO", 954.1), ("BPFI", 1447.3))}


@dataclass(frozen=True)
class Baseline:
    scales: tuple[float, float, float]
    ok_env: np.ndarray

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data.get("schema_version") != "V3.4":
            raise ValueError("NMB-1140 基线版本必须为 V3.4")
        scales = tuple(float(data[key]) for key in ("scO", "scI", "scB"))
        envelope = np.asarray(data["okEnv"], dtype=np.float64)
        if not all(np.isfinite(s) and s > 0 for s in scales):
            raise ValueError("无效的 NMB-1140 分型缩放系数")
        if envelope.shape != (25600,) or not np.isfinite(envelope).all() or (envelope < 0).any():
            raise ValueError("合格包络线需含 25,600 个非负有限值")
        return cls(scales, envelope)
