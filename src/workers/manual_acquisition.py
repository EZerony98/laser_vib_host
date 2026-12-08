from src.algo.v34_engine import evaluate
from src.algo.v34_params import FROZEN_V34
from src.plc.decisions import disposition
from src.plc.fins_automation import Outcome


def collect(driver, cancel, publish, on_samples, *, params=FROZEN_V34):
    """Keep recording consecutive complete windows until the operator stops."""
    try:
        with driver.stream(cancel=cancel, on_samples=on_samples) as captures:
            for capture in captures:
                if cancel.is_set():
                    break
                result = evaluate(capture.spectrum, params)
                if cancel.is_set():
                    break
                output, reason = disposition(result, 1, params)
                publish(Outcome(output, 1, capture, result, message=reason, params=params))
    except Exception as exc:
        if not cancel.is_set():
            return str(exc)
    return ""
