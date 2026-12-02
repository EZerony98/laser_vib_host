from src.algo.v34_engine import evaluate
from src.plc.decisions import RESULT_OUTPUTS
from src.plc.fins_automation import Outcome


def collect(driver, cancel, publish, on_samples):
    """Keep recording consecutive complete windows until the operator stops."""
    try:
        with driver.stream(cancel=cancel, on_samples=on_samples) as captures:
            for capture in captures:
                if cancel.is_set():
                    break
                result = evaluate(capture.spectrum)
                if cancel.is_set():
                    break
                publish(Outcome(RESULT_OUTPUTS.get(result.zone, "RET"), 1, capture, result))
    except Exception as exc:
        if not cancel.is_set():
            return str(exc)
    return ""
