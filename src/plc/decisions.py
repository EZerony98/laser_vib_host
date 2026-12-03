from src.algo.v34_engine import Zone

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
