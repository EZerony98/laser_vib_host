from src.algo.v34_engine import Zone, classify
from src.algo.v34_params import FROZEN_V34

RETRIES = {
    Zone.LOSS: ("optical", 300), Zone.DEFOCUS: ("optical", 300),
    Zone.SPEED: ("speed", 300),
    Zone.WARNING: ("warn090", 200), Zone.SPECKLE: ("speckle", 200),
}
RESULT_OUTPUTS = {Zone.OK: "OK", Zone.NG: "NG"}
SPECKLE_PASS = "高散斑放行（按复测 Sev）"


def retry_delay_ms(zone, config):
    retry = RETRIES.get(zone)
    if retry and config.get("auto_insitu_retest_on_" + retry[0], True):
        return retry[1]
    return 0


def disposition(result, attempts, params=FROZEN_V34, *, final=False):
    output = RESULT_OUTPUTS.get(result.zone)
    if output is not None:
        return output, ""
    if attempts >= 2:
        if result.zone == Zone.SPECKLE:
            policy = params.speckle_retry_fail_policy
            if policy == "PASS_BY_SEV":
                return (("NG", "") if result.severity >= params.sev_ng_threshold else ("OK", SPECKLE_PASS))
            if policy == "RET_ALARM":
                return "RET", "复测仍高散斑，保持原点位待复核"
        return "NG", "原位重测后仍异常，自动判 NG"
    if final:
        return "NG", "自动补采已关闭，测量异常判 NG"
    return "RET", ""


REASONS = {
    Zone.OK: "合格放行",
    Zone.NG: "不良判退",
    Zone.SPEED: "未启转或转速偏离，检查驱动供电和转速",
    Zone.WARNING: "临界预警",
    Zone.SPECKLE: "高散斑",
    Zone.LOSS: "无回光，检查激光对准",
    Zone.DEFOCUS: "散斑饱和，检查焦距",
}

CATEGORY_LABELS = {
    "pass": "合格", "bearing_limit": "轴承超限", "measurement_error": "测量异常",
    "borderline": "临界待复核", "unknown": "未分类",
}


def result_category(output, zone=None):
    if zone == Zone.NG:
        return "bearing_limit"
    if zone == Zone.WARNING:
        return "borderline"
    if zone in (Zone.LOSS, Zone.DEFOCUS, Zone.SPEED, Zone.SPECKLE) or output == "RET":
        return "measurement_error"
    if output == "OK":
        return "pass"
    return "unknown"


def recorded_category(output, metrics):
    if metrics.get("result_category") in CATEGORY_LABELS:
        return metrics["result_category"]
    fields = ("FM", "FH", "A300", "A600", "F1X", "Sev_34")
    values = [metrics.get(field) for field in fields]
    zone = classify(*values) if output != "OK" and all(isinstance(value, (int, float)) for value in values) else None
    return result_category(output, zone)
