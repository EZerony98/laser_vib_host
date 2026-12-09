from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite


LIMITS = {
    "sev_ng_threshold": ("直判 NG 门限", 0.80, 3.00),
    "sev_warn_threshold": ("临界预警下限", 0.50, 1.50),
    "fm_loss_hard": ("无回光硬下限", 0.05, 5.00),
    "fm_loss_soft": ("弱回光联合下限", 0.10, 10.00),
    "fh_speckle_threshold": ("FH 高散斑触发线", 15.0, 90.0),
    "sev_speckle_floor": ("高散斑复测下限", 0.40, 1.05),
    "floor_saturation_max": ("FM / FH 饱和上限", 50.0, 500.0),
    "spin_min_amp": ("启转最小幅值", 5.0, 100.0),
    "sn_c_add": ("Reg F 阻尼", 0.5, 20.0),
    "sn_min_mid": ("Reg F 中频软下限", 0.5, 20.0),
    "sn_min_high": ("Reg F 高频软下限", 0.5, 20.0),
    "fm_norm_min": ("FM 归一化软下限", 0.0, 20.0),
    "fh_norm_min": ("FH 归一化软下限", 0.0, 30.0),
    "fu_norm_min": ("FU 归一化软下限", 0.0, 30.0),
    "fh_comp_k": ("FH 补偿系数 k", 0.0, 0.30),
}
SPECKLE_POLICIES = {"FORCE_NG": "判 NG", "RET_ALARM": "测量异常待复核", "PASS_BY_SEV": "按复测 Sev 判定"}


@dataclass(frozen=True)
class V34Params:
    sev_ng_threshold: float = 1.05
    sev_warn_threshold: float = 0.90
    fm_loss_hard: float = 0.35
    fm_loss_soft: float = 1.0
    fh_speckle_threshold: float = 26.0
    sev_speckle_floor: float = 0.70
    floor_saturation_max: float = 100.0
    spin_min_amp: float = 20.0
    sn_c_add: float = 2.0
    sn_min_mid: float = 3.5
    sn_min_high: float = 6.5
    fh_comp_k: float = 0.0
    rule_enabled: tuple[bool, ...] = (True,) * 6
    rule_scale: tuple[float, ...] = (1.0,) * 6
    speckle_retry_fail_policy: str = "FORCE_NG"
    fm_norm_min: float = 0.0
    fh_norm_min: float = 0.0
    fu_norm_min: float = 0.0
    prioritize_speed_over_soft_loss: bool = False

    def __post_init__(self):
        for key, (label, lo, hi) in LIMITS.items():
            value = getattr(self, key)
            if type(value) not in (float, int) or not isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{label}须在 {lo:g}–{hi:g} 之间")
            object.__setattr__(self, key, float(value))
        if self.sev_warn_threshold >= self.sev_ng_threshold or self.sev_speckle_floor >= self.sev_ng_threshold:
            raise ValueError("预警和高散斑下限须小于直判 NG 门限")
        if type(self.prioritize_speed_over_soft_loss) is not bool:
            raise ValueError("未启转优先于弱回光提示须为布尔值")
        if not self.prioritize_speed_over_soft_loss and self.fm_loss_hard > self.fm_loss_soft:
            raise ValueError("无回光硬下限须小于或等于弱回光联合下限")
        switches, scales = tuple(self.rule_enabled), tuple(self.rule_scale)
        if len(switches) != 6 or not all(type(value) is bool for value in switches) or not any(switches):
            raise ValueError("R1–R6 须填 6 个开关，且至少启用一条规则")
        if len(scales) != 6 or not all(type(value) in (float, int) and 0.5 <= value <= 2.0 for value in scales):
            raise ValueError("R1–R6 的倍率须在 0.50–2.00 之间")
        if self.speckle_retry_fail_policy not in SPECKLE_POLICIES:
            raise ValueError("高散斑补采策略无效")
        object.__setattr__(self, "rule_enabled", switches)
        object.__setattr__(self, "rule_scale", tuple(map(float, scales)))

    def snapshot(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def revision(self):
        if self == FROZEN_V34:
            return PRODUCTION_PROFILE
        digest = sha256(self.snapshot().encode()).hexdigest()[:12]
        return f"V3.4-Custom(FH={self.fh_speckle_threshold:g},k={self.fh_comp_k:g})-{digest}"


FROZEN_V34 = V34Params()
PRODUCTION_PROFILE = "V3.4-Default"
TRIAL_V34 = V34Params(speckle_retry_fail_policy="PASS_BY_SEV")


@dataclass(frozen=True)
class ExperimentProfile:
    enabled: bool = False
    enable_despeckle: bool = False
    enable_envelope: bool = True
    params: V34Params = TRIAL_V34
    production_params: V34Params = FROZEN_V34

    def __post_init__(self):
        if not all(type(flag) is bool for flag in (self.enabled, self.enable_despeckle, self.enable_envelope)):
            raise ValueError("试验开关必须为布尔值")
        if not isinstance(self.params, V34Params) or not isinstance(self.production_params, V34Params):
            raise ValueError("V3.4 判定参数无效")

    @classmethod
    def load(cls, path):
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("试验配置必须为 JSON 对象")
        params = V34Params(**data.pop("params")) if "params" in data else TRIAL_V34
        production_params = V34Params(**data.pop("production_params", {}))
        return cls(params=params, production_params=production_params, **data)

    def snapshot(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def trial_snapshot(self):
        settings = asdict(self)
        settings.pop("production_params")
        return json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def revision(self):
        return "V3.4-Lab-" + sha256(("2:" + self.trial_snapshot()).encode()).hexdigest()[:12]
