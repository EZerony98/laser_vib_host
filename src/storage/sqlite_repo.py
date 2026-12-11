import json
from collections import Counter
import os
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np

from src.algo.fft_asd import Calibration, Spectrum
from src.algo.spectrum_csv import read_spectrum, write_compact_spectrum_csv
from src.daq.base_driver import Capture
from src.plc.decisions import recorded_category
from .csv_exporter import read_archived_waveform, write_record_csv, write_waveform_csv


def file_prefix(serial, now, run_id):
    serial = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", serial)[:80].strip(" .") or "无SN"
    if re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]", serial.split(".", 1)[0].rstrip(), re.IGNORECASE):
        serial = f"_{serial}"
    return f"{now:%Y-%m-%d}/{serial}_{now:%Y%m%d-%H%M%S}_{run_id}"


@dataclass(frozen=True)
class RunIdentity:
    model: str = ""
    operator: str = ""
    tray: str = ""
    position: int | None = None
    serial: str = ""
    batch_id: int | None = None


@dataclass(frozen=True)
class TrayBatch:
    id: int
    tray: int
    model: str
    operator: str
    started: str
    pending: int | None
    results: dict[int, str]
    interrupted: tuple[int, ...] = ()

    def skipped(self, limit, *, finished=False):
        frontier = limit + 1 if finished else max(self.pending or 0, *self.results, 0)
        return tuple(position for position in range(1, frontier)
                     if position not in self.results and position not in self.interrupted)


class Repository:
    def __init__(self, path):
        self.path = Path(path)
        self.sn_dir = self.path.parent / "by_sn"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY, time TEXT NOT NULL, source TEXT NOT NULL,
                output TEXT NOT NULL, attempts INTEGER NOT NULL, detail TEXT NOT NULL,
                metrics TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'production')""")
            columns = {column[1] for column in db.execute("PRAGMA table_info(runs)")}
            for name, declaration in (
                ("mode", "TEXT NOT NULL DEFAULT 'production'"),
                ("model", "TEXT NOT NULL DEFAULT ''"), ("operator", "TEXT NOT NULL DEFAULT ''"),
                ("tray", "TEXT NOT NULL DEFAULT ''"), ("position", "INTEGER"),
                ("serial", "TEXT NOT NULL DEFAULT ''"), ("batch_id", "INTEGER"),
                ("raw_saved", "INTEGER"), ("spectrum_saved", "INTEGER"),
                ("file_prefix", "TEXT"), ("raw_calibration", "TEXT"),
                ("compact_archive", "INTEGER NOT NULL DEFAULT 0"),
                ("archive_root", "TEXT"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE runs ADD COLUMN {name} {declaration}")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tray_batches (
                    id INTEGER PRIMARY KEY, tray INTEGER NOT NULL, model TEXT NOT NULL,
                    operator TEXT NOT NULL, started TEXT NOT NULL, pending INTEGER,
                    finished TEXT, disposition TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_open_batch_per_tray ON tray_batches(tray)
                    WHERE finished IS NULL;
                CREATE INDEX IF NOT EXISTS runs_by_batch ON runs(batch_id, id);
                CREATE UNIQUE INDEX IF NOT EXISTS one_final_result_per_point ON runs(batch_id, position)
                    WHERE batch_id IS NOT NULL AND output IN ('OK', 'NG');
            """)

            batch_columns = {column[1] for column in db.execute("PRAGMA table_info(tray_batches)")}
            if "mapping_cycle" not in batch_columns:
                db.execute("ALTER TABLE tray_batches ADD COLUMN mapping_cycle TEXT")
            if "interrupted_positions" not in batch_columns:
                db.execute("ALTER TABLE tray_batches ADD COLUMN interrupted_positions TEXT NOT NULL DEFAULT '[]'")
            db.executescript("""
                CREATE UNIQUE INDEX IF NOT EXISTS one_batch_per_mapping ON tray_batches(mapping_cycle);
                CREATE TABLE IF NOT EXISTS mes_outbox (
                    run_id INTEGER PRIMARY KEY REFERENCES runs(id),
                    record_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT, uploaded_at TEXT, shared_at TEXT
                );
            """)

            outbox_columns = {column[1] for column in db.execute("PRAGMA table_info(mes_outbox)")}
            if "shared_at" not in outbox_columns:
                db.execute("ALTER TABLE mes_outbox ADD COLUMN shared_at TEXT")

    def connect(self):
        return sqlite3.connect(self.path, timeout=0.5, uri=True)

    def raw_path(self, run_id):
        return self.path.parent / "raw" / f"run_{run_id}.npz"

    def archive_path(self, prefix, kind, *, root=None):
        return (Path(root) if root is not None else self.sn_dir) / f"{prefix}_{kind}.csv"

    def archived_file(self, item, kind):
        primary = self.archive_path(item["file_prefix"], kind)
        root = item.get("archive_root")
        if root:
            archived = self.archive_path(item["file_prefix"], kind, root=root)
            if archived.is_file() or not primary.is_file():
                return archived
        return primary

    def spectrum_path(self, item):
        if item.get("file_prefix"):
            return self.archived_file(item, "原始FFT")
        return self.path.parent / "raw" / f"spectrum_run_{item['id']}.csv"

    def archived_waveform_path(self, item):
        return self.archived_file(item, "原始时域")

    def waveform_path(self, run_id):
        return self.path.parent / "raw" / f"waveform_run_{run_id}.csv"

    def last_id(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT coalesce(max(id), 0) FROM runs").fetchone()[0]

    def run(self, run_id):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            return dict(row) if row else None

    def open_batch(self, tray):
        with closing(self.connect()) as db:
            return self._open_batch(db, tray)

    @staticmethod
    def _open_batch(db, tray):
        row = db.execute(
            """SELECT id,tray,model,operator,started,pending,interrupted_positions
               FROM tray_batches WHERE tray=? AND finished IS NULL""",
            (tray,)).fetchone()
        if row is None:
            return None
        results = dict(db.execute(
            "SELECT position,output FROM runs WHERE batch_id=? AND output IN ('OK','NG')", (row[0],)))
        return TrayBatch(*row[:-1], results, tuple(json.loads(row[-1])))

    def begin_batch(self, tray, model, operator, *, mapping_cycle=None, replaces=None):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            started = datetime.now().isoformat(timespec="seconds")
            if replaces is not None:
                changed = db.execute("""UPDATE tray_batches SET finished=?, disposition='superseded'
                                        WHERE id=? AND tray=? AND finished IS NULL""",
                                     (started, replaces, tray)).rowcount
                if changed != 1:
                    raise ValueError(f"托盘 {tray} 的旧断点已改变")
            else:
                batch = self._open_batch(db, tray)
                if batch is not None:
                    if batch.model != model:
                        raise ValueError(f"托盘 {tray} 的断点属于型号 {batch.model}，请选择该型号或清空该托盘断点")
                    return batch
            cursor = db.execute("""INSERT INTO tray_batches(tray, model, operator, started, mapping_cycle)
                                  VALUES(?, ?, ?, ?, ?)""", (tray, model, operator, started, mapping_cycle))
            return TrayBatch(cursor.lastrowid, tray, model, operator, started, None, {})

    def begin_position(self, batch_id, position):
        with closing(self.connect()) as db, db:
            changed = db.execute(
                "UPDATE tray_batches SET pending=? WHERE id=? AND finished IS NULL AND (pending IS NULL OR pending=?)",
                (position, batch_id, position)).rowcount
            if changed != 1:
                raise ValueError("托盘断点已改变，无法开始采集")

    def advance_interrupted_position(self, batch):
        if batch.pending is None:
            raise ValueError("托盘没有待处理的中断点位")
        position = batch.pending + 1
        interrupted = (*batch.interrupted, batch.pending)
        with closing(self.connect()) as db, db:
            changed = db.execute(
                """UPDATE tray_batches SET pending=?, interrupted_positions=?
                   WHERE id=? AND pending=? AND finished IS NULL""",
                (position, json.dumps(interrupted), batch.id, batch.pending)).rowcount
            if changed != 1:
                raise ValueError("托盘断点已改变，请重新核对点位")
        return replace(batch, pending=position, interrupted=interrupted)

    def mapping_cycle(self, batch_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT mapping_cycle FROM tray_batches WHERE id=?", (batch_id,)).fetchone()
        return row[0] if row else None

    def mapping_cycle_used(self, cycle):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM tray_batches WHERE mapping_cycle=?", (cycle,)).fetchone() is not None

    def pending_mes(self, limit, *, run_id=None):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("""
                SELECT r.id, o.record_id, o.payload, o.status, r.raw_saved, r.spectrum_saved,
                       r.source, r.file_prefix, r.raw_calibration, r.compact_archive, r.archive_root
                FROM mes_outbox o JOIN runs r ON r.id=o.run_id
                WHERE o.shared_at IS NULL AND (? IS NULL OR o.run_id=?)
                ORDER BY o.attempts, o.run_id LIMIT ?
            """, (run_id, run_id, limit))]

    def pending_mes_count(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT count(*) FROM mes_outbox WHERE status='pending'").fetchone()[0]

    def mark_mes_shared(self, run_id, status):
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE mes_outbox SET status=?,shared_at=?,last_error=NULL WHERE run_id=?""",
                       ("uploaded" if status == "uploaded" else "shared",
                        datetime.now().isoformat(timespec="seconds"), run_id))

    def mark_share_failed(self, run_id, error):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE mes_outbox SET attempts=attempts+1,last_error=? WHERE run_id=?",
                       (error, run_id))

    def reconcile_shared_uploads(self, shared_path):
        with closing(self.connect()) as db, db:
            if Path(shared_path).resolve() == self.path.resolve():
                outbox = "upload_outbox"
            else:
                db.execute("ATTACH DATABASE ? AS legacy", (Path(shared_path).resolve().as_uri() + "?mode=ro",))
                outbox = "legacy.upload_outbox"
            db.execute(f"""UPDATE mes_outbox SET status='uploaded',uploaded_at=(
                         SELECT s.uploaded_at FROM {outbox} s WHERE s.entity_type='spectrum_result'
                         AND s.entity_id=mes_outbox.record_id)
                         WHERE status='shared' AND EXISTS (SELECT 1 FROM {outbox} s
                         WHERE s.entity_type='spectrum_result' AND s.entity_id=mes_outbox.record_id
                         AND s.status='uploaded')""")

    def finish_batch(self, batch_id, when, *, discarded=False):
        with closing(self.connect()) as db, db:
            changed = db.execute(
                """UPDATE tray_batches SET finished=?, disposition=? WHERE id=? AND finished IS NULL
                   AND (? OR pending IS NULL)""",
                (when, "discarded" if discarded else "completed", batch_id, discarded)).rowcount
            if changed != 1:
                raise ValueError("托盘仍有待测点位或断点已关闭")

    def save(self, source, output, attempts, detail, metrics, capture=None, *,
             mode="production", identity=RunIdentity(), mapping_cycle=None, mes_payload=None):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            files = []
            try:
                if identity.batch_id is not None and mapping_cycle is not None:
                    changed = db.execute("""UPDATE tray_batches SET mapping_cycle=?
                            WHERE id=? AND (mapping_cycle IS NULL OR mapping_cycle=?)""",
                            (mapping_cycle, identity.batch_id, mapping_cycle)).rowcount
                    if changed != 1:
                        raise ValueError("托盘的 SN 绑定批次已改变")
                if identity.batch_id is not None and output in ("OK", "NG"):
                    changed = db.execute(
                        "UPDATE tray_batches SET pending=NULL WHERE id=? AND pending=? AND finished IS NULL",
                        (identity.batch_id, identity.position)).rowcount
                    if changed != 1:
                        raise ValueError("托盘断点已改变，拒绝保存点位判定")
                now = datetime.now()
                has_waveform = capture is not None and capture.voltage is not None
                cursor = db.execute(
                    """INSERT INTO runs(time,source,output,attempts,detail,metrics,mode,
                       model,operator,tray,position,serial,batch_id,raw_saved,spectrum_saved,compact_archive)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (now.isoformat(timespec="seconds"), source, output,
                     attempts, detail, json.dumps(metrics, allow_nan=False), mode, identity.model,
                     identity.operator, identity.tray, identity.position, identity.serial, identity.batch_id,
                     has_waveform, capture is not None, capture is not None))
                run_id = cursor.lastrowid
                prefix = file_prefix(identity.serial, now, run_id)
                db.execute("UPDATE runs SET file_prefix=? WHERE id=?", (prefix, run_id))
                row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
                report = self.archive_path(prefix, "测试数据")
                self.write_atomic(report, lambda stream: write_record_csv(stream, (row,)))
                files.append(report)
                if has_waveform:
                    path = self.archive_path(prefix, "原始时域")
                    self.write_atomic(path, lambda stream: write_waveform_csv(stream, capture))
                    files.append(path)
                if capture is not None:
                    path = self.archive_path(prefix, "原始FFT")
                    self.write_atomic(path, lambda stream: write_compact_spectrum_csv(stream, capture.spectrum))
                    files.append(path)
                if mes_payload is not None:
                    db.execute("""INSERT INTO mes_outbox(run_id,record_id,payload) VALUES(?,?,?)
                                   ON CONFLICT(record_id) DO UPDATE SET run_id=excluded.run_id,
                                   payload=excluded.payload,status='pending',shared_at=NULL,uploaded_at=NULL,
                                   last_error=NULL,attempts=0""",
                               (run_id, mes_payload["record_id"],
                                json.dumps(mes_payload, ensure_ascii=False, allow_nan=False)))
                db.commit()
                return run_id
            except (OSError, ValueError, sqlite3.Error):
                for path in files:
                    path.unlink(missing_ok=True)
                raise

    @staticmethod
    def write_atomic(path, write):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                write(stream)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                temp.replace(path)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)

    def capture(self, item):
        prefix = item.get("file_prefix")
        if not prefix and item.get("raw_saved") != 0:
            entry = self.raw_path(item["id"])
            if entry.is_file():
                with np.load(entry, allow_pickle=False) as raw:
                    spectrum = Spectrum(raw["asd_int"], raw["asd_full"])
                    calibration = Calibration(**json.loads(str(raw["calibration"]))) if "calibration" in raw else None
                    return Capture(item["source"], spectrum, raw["voltage"] if "voltage" in raw else None, calibration)
        spectrum_path = self.spectrum_path(item)
        if item.get("spectrum_saved") == 0 or not spectrum_path.is_file():
            return None
        spectrum = read_spectrum(spectrum_path)
        if item.get("compact_archive"):
            path = self.archived_waveform_path(item)
            waveform = read_archived_waveform(path) if item.get("raw_saved") and path.is_file() else None
            return Capture(item["source"], spectrum, archived_waveform=waveform, compact_spectrum=True)
        if prefix and item.get("raw_saved"):
            waveform = self.archived_waveform_path(item)
            if waveform.is_file():
                voltage = np.loadtxt(waveform, delimiter=",", skiprows=1, usecols=1, ndmin=1)
                settings = item.get("raw_calibration")
                calibration = Calibration(**json.loads(settings)) if settings else None
                return Capture(item["source"], spectrum, voltage, calibration)
        return Capture(item["source"], spectrum)

    def save_experiment(self, run_id, observations):
        row = self.run(run_id)
        if row is None:
            return
        metrics = json.loads(row["metrics"])
        metrics.update(observations)
        row["metrics"] = json.dumps(metrics, allow_nan=False)
        with closing(self.connect()) as db, db:
            db.execute("UPDATE runs SET metrics=? WHERE id=?", (row["metrics"], run_id))
        if row["file_prefix"]:
            path = self.archived_file(row, "测试数据")
            self.write_atomic(path, lambda stream: write_record_csv(stream, (row,)))

    def monthly_archive_rows(self, start, end):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            cursor = db.execute("""
                SELECT r.id, r.file_prefix, r.archive_root, r.raw_saved, r.spectrum_saved,
                       o.status AS mes_status, r.mode, r.serial, r.output
                FROM runs r LEFT JOIN mes_outbox o ON o.run_id=r.id
                WHERE r.time>=? AND r.time<? AND r.file_prefix IS NOT NULL
                ORDER BY r.id
            """, (start, end))
            for row in cursor:
                yield dict(row)

    def set_archive_root(self, run_id, archive_root):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE runs SET archive_root=? WHERE id=?", (str(archive_root), run_id))

    def rows(self, output="", limit=None, after="", before="", *, after_id=0, mode="", batch_id=None):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                """SELECT * FROM runs WHERE (?='' OR output=?)
                   AND time>=? AND (?='' OR time<?) AND id>? AND (?='' OR mode=?)
                   AND (? IS NULL OR batch_id=?) ORDER BY id DESC LIMIT ?""",
                (output, output, after, before, before, after_id, mode, mode, batch_id, batch_id,
                 limit if limit is not None else -1))]

    def shift_stats(self):
        now = datetime.now()
        start = now.replace(hour=8 if now.hour < 20 else 20, minute=0, second=0, microsecond=0)
        if start > now:
            start -= timedelta(hours=12)
        with closing(self.connect()) as db:
            rows = db.execute("SELECT output,attempts,metrics FROM runs WHERE time>=? AND mode='production'",
                              (start.isoformat(),)).fetchall()
        counts = Counter(output for output, _, _ in rows)
        direct = sum(output == "OK" and attempts == 1 for output, attempts, _ in rows)
        classified = [(output, recorded_category(output, json.loads(metrics))) for output, _, metrics in rows]
        categories = Counter(category for _, category in classified)
        categories["speckle_pass"] = sum(output == "OK" and category == "measurement_error"
                                         for output, category in classified)
        return len(rows), counts["OK"], counts["NG"], direct, counts["RET"], categories
