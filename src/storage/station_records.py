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
from .traceability import result_payload
from .tray_mapping import ProductMappingNotFoundError

LOGGER = logging.getLogger(__name__)


class StationRecords:
    def __init__(self, repo, root, settings, traceability=None):
        self.repo = repo
        self.traceability = traceability
        self.exports = Path(root) / settings["export_dir"]
        mapping = settings.get("tray_mapping_db")
        self.mapping = (Path(root) / mapping).resolve() if mapping else None

    def find_product(self, identity):
        tray, position = identity.tray, identity.position
        if not tray or position is None:
            return None
        cycle = self.repo.mapping_cycle(identity.batch_id) if identity.batch_id is not None else None
        product = None
        try:
            if self.traceability is not None:
                try:
                    product = self.traceability.resolve_product(tray, position, cycle)
                except ProductMappingNotFoundError:
                    pass
            if product is None and self.mapping is not None:
                with closing(sqlite3.connect(self.mapping.as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
                    db.row_factory = sqlite3.Row
                    row = db.execute("""
                        SELECT p.product_sn, p.tray_cycle_id, p.tray_id, p.tray_slot
                        FROM tray_products p JOIN tray_cycles c ON c.tray_cycle_id=p.tray_cycle_id
                        WHERE p.tray_id=? AND p.tray_slot=?
                            AND ((? IS NULL AND c.status='active') OR c.tray_cycle_id=?)
                        ORDER BY c.loaded_at DESC LIMIT 1
                    """, (str(tray), position, cycle, cycle)).fetchone()
                    product = dict(row) if row else None
            if (product and identity.batch_id is not None and cycle is None
                    and self.repo.mapping_cycle_used(product["tray_cycle_id"])):
                # A reused pallet must get a fresh run-in binding.
                return None
        except sqlite3.Error as exc:
            LOGGER.warning("无法读取托盘 %s 点位 %s 的 SN 映射：%s", tray, position, exc)
        return product

    def save(self, identity, outcome, *, archive, mode="production"):
        product = self.find_product(identity)
        serial = identity.serial or (str(product["product_sn"]).strip() if product else "")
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
        mes_payload = None
        if self.traceability is not None and outcome.output in ("OK", "NG"):
            if product is not None and product["product_sn"] == serial:
                mes_payload = result_payload(identity, product, outcome, metrics, self.traceability.station_code)
            elif mode == "production":
                detail = " · ".join(filter(None, (detail, "缺少已核对的托盘 SN 绑定，结果仅本地保存")))
                LOGGER.warning("MES未入队：托盘 %s 点位 %s 未匹配有效产品绑定", identity.tray, identity.position)
        run_id = self.repo.save(
            source, outcome.output, outcome.attempts, detail, metrics, capture if archive else None,
            archive_spectrum=capture.spectrum if archive and capture is not None else None,
            mode=mode, identity=identity, mapping_cycle=product["tray_cycle_id"] if product else None,
            mes_payload=mes_payload,
        )
        if mes_payload is not None:
            try:
                error = self.traceability.share(run_id=run_id)
            except (OSError, sqlite3.Error) as exc:
                error = str(exc)
            if error:
                detail = " · ".join(filter(None, (detail, "共享追溯待重试")))
                self.traceability.report(f"MES 共享追溯待重试 · {error}")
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
