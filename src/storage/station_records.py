from contextlib import closing
from dataclasses import replace
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
import logging
import re
import sqlite3

import numpy as np

from src.daq.base_driver import ac_signal
from src.plc.decisions import REASONS
from .csv_exporter import write_record_rows

LOGGER = logging.getLogger(__name__)


class StationRecords:
    def __init__(self, repo, root, settings):
        self.repo = repo
        self.exports = Path(root) / settings["export_dir"]
        mapping = settings.get("tray_mapping_db")
        self.mapping = (Path(root) / mapping).resolve() if mapping else None

    def find_serial(self, tray, position):
        if self.mapping is None or not tray or position is None:
            return ""
        try:
            with closing(sqlite3.connect(self.mapping.as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
                row = db.execute(
                    """SELECT p.product_sn FROM tray_products p JOIN tray_cycles c
                       ON c.tray_cycle_id=p.tray_cycle_id
                       WHERE p.tray_id=? AND p.tray_slot=? AND c.status='active'
                       ORDER BY c.loaded_at DESC LIMIT 1""", (tray, position)).fetchone()
            return str(row[0]).strip() if row else ""
        except sqlite3.Error as exc:
            LOGGER.warning("无法读取托盘 %s 点位 %s 的 SN 映射：%s", tray, position, exc)
            return ""

    def save(self, identity, outcome, *, archive, mode="production"):
        serial = identity.serial or self.find_serial(identity.tray, identity.position)
        identity = replace(identity, serial=serial)
        source = f"托盘 {identity.tray}" if identity.tray else ""
        if identity.position is not None:
            source += f" / 点位 {identity.position}"
        items = [source.strip(), identity.model, serial]
        if outcome.capture is not None:
            items.append(outcome.capture.source)
        if mode == "manual":
            items.insert(0, "手动采集")
        source = " · ".join(filter(None, items))
        detail, metrics = outcome.message, {}
        if outcome.result is not None:
            result = outcome.result
            thresholds = [f"R{i} {score:.2f}×" for i, score in enumerate(result.rules, 1) if score >= 1]
            detail = " · ".join(filter(None, (REASONS[result.zone], *thresholds, detail)))
            metrics = result.metrics()
        capture = outcome.capture
        if capture is not None and capture.voltage is not None:
            signal, unit = ac_signal(capture.voltage, capture.calibration)
            metrics.update(RMS=float(np.sqrt(np.mean(signal**2))), Vpp=float(np.ptp(signal)))
            metrics["时域单位"] = unit
        self.repo.save(source, outcome.output, outcome.attempts, detail, metrics,
                       capture if archive else None,
                       archive_spectrum=capture.spectrum if archive and capture is not None else None,
                       mode=mode, identity=identity)
        return source, detail

    def finish(self, batch, skipped):
        now = datetime.now()
        model_dir = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", batch.model).strip(" .")
        model_dir = "model_" + model_dir
        folder = self.exports / model_dir / now.strftime("%Y-%m-%d")
        path = folder / f"records_tray_{batch.tray}_{batch.id}.csv"
        finished = now.isoformat(timespec="seconds")
        summary = (
            ("型号", batch.model, "托盘编号", batch.tray, "操作员", batch.operator),
            ("开始时间", batch.started.replace("T", " "), "完成时间", finished.replace("T", " ")),
            ("频谱实测数量", len(batch.results), "跑合跳过数量", len(skipped),
             "跑合跳过位置", ",".join(map(str, skipped))),
        )
        rows = self.repo.rows(batch_id=batch.id)

        def write(stream):
            wrapper = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
            try:
                # The last step in the CSV preserves chronological order across retries.
                write_record_rows(wrapper, reversed(rows), summary=summary)
                wrapper.flush()
            finally:
                wrapper.detach()

        self.repo.write_atomic(path, write)
        self.repo.finish_batch(batch.id, finished)
        return path
