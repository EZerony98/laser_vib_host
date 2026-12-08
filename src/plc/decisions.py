from src.algo.v34_engine import Zone, classify

RETRIES = {
    Zone.LOSS: ("optical", 300), Zone.DEFOCUS: ("optical", 300),
    Zone.SPEED: ("speed", 300),
    Zone.WARNING: ("warn090", 200), Zone.SPECKLE: ("speckle", 200),
}
RESULT_OUTPUTS = {Zone.OK: "OK", Zone.NG: "NG"}


def retry_delay_ms(zone, config):
    retry = RETRIES.get(zone)
    if retry and config.get("auto_insitu_retest_on_" + retry[0], True):
        return retry[1]
    return 0


REASONS = {
    Zone.OK: "合格放行",
    Zone.NG: "不良判退",
    Zone.SPEED: "未启转或转速偏离",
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
    if output == "OK":
        return "pass"
    if zone == Zone.NG:
        return "bearing_limit"
    if zone == Zone.WARNING:
        return "borderline"
    if zone in (Zone.LOSS, Zone.DEFOCUS, Zone.SPEED, Zone.SPECKLE) or output == "RET":
        return "measurement_error"
    return "unknown"


def recorded_category(output, metrics):
    if metrics.get("result_category") in CATEGORY_LABELS:
        return metrics["result_category"]
    fields = ("FM", "FH", "A300", "A600", "F1X", "Sev_34")
    values = [metrics.get(field) for field in fields]
    zone = classify(*values) if output != "OK" and all(isinstance(value, (int, float)) for value in values) else None
    return result_category(output, zone)
