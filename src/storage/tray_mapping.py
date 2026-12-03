"""兼容旧频谱数据库的托盘映射。"""

import json
import sqlite3
from uuid import uuid4
from contextlib import closing
from datetime import datetime
from pathlib import Path


class ProductMappingNotFoundError(LookupError):
    pass


def local_timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class TraceabilityStore:
    def __init__(self, database_path, *, initialize=True):
        self.database_path = Path(database_path)
        if initialize:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize_schema()

    def _connect(self, *, readonly=False, timeout=5):
        if readonly:
            uri = self.database_path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=0.25)
        else:
            connection = sqlite3.connect(str(self.database_path), timeout=timeout)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if not readonly:
            connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize_schema(self):
        with closing(self._connect()) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS tray_cycles (
                    tray_cycle_id TEXT PRIMARY KEY,
                    tray_id TEXT NOT NULL,
                    loaded_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    received_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tray_cycles_active
                ON tray_cycles(tray_id, status, loaded_at);

                CREATE TABLE IF NOT EXISTS tray_products (
                    tray_cycle_id TEXT NOT NULL,
                    tray_id TEXT NOT NULL,
                    tray_slot INTEGER NOT NULL CHECK(tray_slot BETWEEN 1 AND 10),
                    product_sn TEXT NOT NULL,
                    scanned_at TEXT NOT NULL,
                    PRIMARY KEY (tray_cycle_id, tray_slot),
                    UNIQUE (tray_cycle_id, product_sn),
                    FOREIGN KEY (tray_cycle_id)
                        REFERENCES tray_cycles(tray_cycle_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_tray_products_lookup
                ON tray_products(tray_id, tray_slot, scanned_at);

                CREATE TABLE IF NOT EXISTS spectrum_results (
                    record_id TEXT PRIMARY KEY,
                    tray_cycle_id TEXT NOT NULL,
                    tray_id TEXT NOT NULL,
                    tray_slot INTEGER NOT NULL CHECK(tray_slot BETWEEN 1 AND 10),
                    product_sn TEXT NOT NULL,
                    station_code TEXT NOT NULL,
                    spectrum_rms_mm_s2 REAL,
                    spectrum_vpp_mm_s2 REAL,
                    spectrum_dominant_frequency_hz REAL,
                    spectrum_dominant_amplitude REAL,
                    spectrum_passed INTEGER,
                    spectrum_result_code TEXT,
                    spectrum_tested_at TEXT NOT NULL,
                    fft_mode TEXT,
                    amplitude_unit TEXT,
                    measurements_json TEXT NOT NULL,
                    upload_status TEXT NOT NULL DEFAULT 'pending',
                    server_received_at TEXT,
                    UNIQUE (tray_cycle_id, tray_slot),
                    FOREIGN KEY (tray_cycle_id)
                        REFERENCES tray_cycles(tray_cycle_id)
                );

                CREATE TABLE IF NOT EXISTS upload_outbox (
                    outbox_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_at TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    uploaded_at TEXT,
                    UNIQUE (entity_type, entity_id)
                );
                """
            )

    def save_mapping_batch(self, payload):
        tray_cycle_id = str(payload.get("tray_cycle_id", "")).strip()
        tray_id = str(payload.get("tray_id", "")).strip()
        loaded_at = str(payload.get("loaded_at", "")).strip()
        items = list(payload.get("items") or [])
        if not tray_cycle_id or not tray_id or not loaded_at:
            raise ValueError("托盘映射缺少 tray_cycle_id、tray_id 或 loaded_at")
        if len(items) != 10:
            raise ValueError("托盘映射必须包含 10 个坑位")

        normalized_items = []
        for item in items:
            tray_slot = int(item.get("tray_slot", 0))
            product_sn = str(item.get("product_sn", "")).strip()
            scanned_at = str(item.get("scanned_at") or loaded_at)
            if not 1 <= tray_slot <= 10 or not product_sn:
                raise ValueError("托盘映射包含无效坑位或空产品 SN")
            normalized_items.append((tray_slot, product_sn, scanned_at))
        if sorted(item[0] for item in normalized_items) != list(range(1, 11)):
            raise ValueError("托盘坑位必须完整覆盖 1 到 10")
        if len({item[1] for item in normalized_items}) != 10:
            raise ValueError("同一托盘批次不能包含重复产品 SN")

        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT tray_id,loaded_at FROM tray_cycles WHERE tray_cycle_id=?", (tray_cycle_id,)
            ).fetchone()
            if existing is not None:
                old = connection.execute(
                    "SELECT tray_slot,product_sn FROM tray_products WHERE tray_cycle_id=? ORDER BY tray_slot",
                    (tray_cycle_id,),
                ).fetchall()
                if (existing["tray_id"] != tray_id or existing["loaded_at"] != loaded_at
                        or [tuple(row) for row in old] != sorted((slot, sn) for slot, sn, _ in normalized_items)):
                    raise ValueError("同一托盘批次号与已保存绑定不一致")
                return self.get_mapping_batch(tray_cycle_id)
            active = connection.execute(
                "SELECT loaded_at FROM tray_cycles WHERE tray_id=? AND status='active'", (tray_id,)
            ).fetchall()
            incoming = datetime.fromisoformat(loaded_at).astimezone()
            latest = max((datetime.fromisoformat(row["loaded_at"]).astimezone() for row in active), default=None)
            status = "superseded" if latest is not None and incoming < latest else "active"
            if status == "active":
                connection.execute(
                    "UPDATE tray_cycles SET status='superseded' WHERE tray_id=? AND status='active'", (tray_id,)
                )
            connection.execute(
                "INSERT INTO tray_cycles(tray_cycle_id,tray_id,loaded_at,status,received_at) VALUES(?,?,?,?,?)",
                (tray_cycle_id, tray_id, loaded_at, status, local_timestamp()),
            )
            connection.executemany(
                """
                INSERT INTO tray_products(
                    tray_cycle_id, tray_id, tray_slot, product_sn, scanned_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (tray_cycle_id, tray_id, tray_slot, product_sn, scanned_at)
                    for tray_slot, product_sn, scanned_at in normalized_items
                ],
            )
        return self.get_mapping_batch(tray_cycle_id)

    def get_mapping_batch(self, tray_cycle_id):
        with closing(self._connect(readonly=True)) as connection:
            cycle = connection.execute(
                "SELECT * FROM tray_cycles WHERE tray_cycle_id = ?",
                (str(tray_cycle_id),),
            ).fetchone()
            if cycle is None:
                raise LookupError("找不到托盘批次：" + str(tray_cycle_id))
            items = connection.execute(
                """
                SELECT tray_slot, product_sn, scanned_at
                FROM tray_products
                WHERE tray_cycle_id = ?
                ORDER BY tray_slot
                """,
                (str(tray_cycle_id),),
            ).fetchall()
        return {
            "schema_version": "1.0",
            "tray_cycle_id": cycle["tray_cycle_id"],
            "tray_id": cycle["tray_id"],
            "loaded_at": cycle["loaded_at"],
            "status": cycle["status"],
            "items": [dict(row) for row in items],
        }

    def resolve_product(self, tray_id, tray_slot, cycle=None):
        with closing(self._connect(readonly=True)) as connection:
            row = connection.execute(
                """
                SELECT p.tray_cycle_id, p.tray_id, p.tray_slot, p.product_sn,
                       p.scanned_at, c.loaded_at
                FROM tray_products AS p
                JOIN tray_cycles AS c ON c.tray_cycle_id = p.tray_cycle_id
                WHERE p.tray_id = ? AND p.tray_slot = ? AND ((? IS NULL AND c.status = 'active') OR c.tray_cycle_id = ?)
                ORDER BY c.loaded_at DESC
                LIMIT 1
                """,
                (str(tray_id).strip(), int(tray_slot), cycle, cycle),
            ).fetchone()
        if row is None:
            raise ProductMappingNotFoundError(
                "找不到托盘 {} 坑位 {} 对应的产品 SN".format(
                    tray_id, tray_slot
                )
            )
        return dict(row)

    def pending_uploads(self, limit=100):
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                """
                SELECT * FROM upload_outbox
                WHERE status = 'pending'
                ORDER BY created_at
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record["payload"] = json.loads(record.pop("payload_json"))
            records.append(record)
        return records

    def mark_upload_succeeded(self, outbox_id, server_received_at=None):
        with closing(self._connect()) as connection, connection:
            outbox = connection.execute(
                "SELECT entity_type, entity_id FROM upload_outbox WHERE outbox_id = ?",
                (str(outbox_id),),
            ).fetchone()
            uploaded_at = server_received_at or local_timestamp()
            connection.execute(
                """
                UPDATE upload_outbox
                SET status = 'uploaded', uploaded_at = ?, last_error = NULL
                WHERE outbox_id = ?
                """,
                (uploaded_at, str(outbox_id)),
            )
            if outbox is not None and outbox["entity_type"] == "spectrum_result":
                connection.execute(
                    """
                    UPDATE spectrum_results
                    SET upload_status = 'uploaded', server_received_at = ?
                    WHERE record_id = ?
                    """,
                    (uploaded_at, str(outbox["entity_id"])),
                )

    def mark_upload_failed(self, outbox_id, message):
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                UPDATE upload_outbox
                SET status = 'pending', retry_count = retry_count + 1,
                    last_error = ?
                WHERE outbox_id = ?
                """,
                (str(message), str(outbox_id)),
            )

    def share_spectrum_result(self, record, *, uploaded=False):
        """Project a durable V3.4 result into the database the legacy host also uses."""
        cycle, slot = record["tray_cycle_id"], record["tray_slot"]
        record_id = record["record_id"]
        keys = ("record_id", "tray_cycle_id", "tray_id", "tray_slot", "product_sn", "station_code",
                "spectrum_rms_mm_s2", "spectrum_vpp_mm_s2", "spectrum_dominant_frequency_hz",
                "spectrum_dominant_amplitude", "spectrum_passed", "spectrum_result_code",
                "spectrum_tested_at", "fft_mode", "amplitude_unit")
        with closing(self._connect(timeout=0.25)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            product = connection.execute("""SELECT product_sn,tray_id FROM tray_products
                                         WHERE tray_cycle_id=? AND tray_slot=?""", (cycle, slot)).fetchone()
            if product is None or tuple(product) != (record["product_sn"], record["tray_id"]):
                raise ProductMappingNotFoundError("共享追溯库中的产品绑定与检测记录不符")
            old = connection.execute("""SELECT record_id,spectrum_tested_at,upload_status
                                     FROM spectrum_results WHERE tray_cycle_id=? AND tray_slot=?""",
                                     (cycle, slot)).fetchone()
            if old is not None:
                prior_time = datetime.fromisoformat(old["spectrum_tested_at"]).astimezone()
                current_time = datetime.fromisoformat(record["spectrum_tested_at"]).astimezone()
                if prior_time >= current_time:
                    if old["record_id"] != record_id:
                        raise ValueError("共享追溯库的记录编号与当前产品不符")
                    return old["upload_status"]
            columns = (*keys, "measurements_json", "upload_status", "server_received_at")
            state = "uploaded" if uploaded else "pending"
            receipt = local_timestamp() if uploaded else None
            values = (*(record.get(key) for key in keys),
                      json.dumps(record["measurements"], ensure_ascii=False, allow_nan=False), state, receipt)
            placeholders = ",".join("?" for _ in columns)
            updates = ",".join(f"{key}=excluded.{key}" for key in columns if key not in keys[:4])
            connection.execute(f"""INSERT INTO spectrum_results({','.join(columns)}) VALUES({placeholders})
                                ON CONFLICT(tray_cycle_id,tray_slot) DO UPDATE SET {updates}""", values)
            connection.execute("""INSERT INTO upload_outbox(
                outbox_id,entity_type,entity_id,payload_json,status,created_at,uploaded_at)
                VALUES (?,'spectrum_result',?,?,?,?,?)
                ON CONFLICT(entity_type,entity_id) DO UPDATE SET payload_json=excluded.payload_json,
                    status=excluded.status, uploaded_at=excluded.uploaded_at,last_error=NULL""",
                (str(uuid4()), record_id, json.dumps(record, ensure_ascii=False, allow_nan=False),
                 state, local_timestamp(), receipt))
            return state

    def upload_status(self, record_id):
        with closing(self._connect(readonly=True)) as connection:
            row = connection.execute("""SELECT status FROM upload_outbox
                    WHERE entity_type='spectrum_result' AND entity_id=?""", (record_id,)).fetchone()
            return row[0] if row else None

    def pending_upload_count(self):
        with closing(self._connect(readonly=True)) as connection:
            return connection.execute("SELECT count(*) FROM upload_outbox WHERE status='pending'").fetchone()[0]

    def mapped_count(self, tray, cycle=None):
        with closing(self._connect(readonly=True)) as connection:
            return connection.execute("""SELECT count(*) FROM tray_products p
                JOIN tray_cycles c ON c.tray_cycle_id=p.tray_cycle_id WHERE p.tray_id=?
                AND ((? IS NULL AND c.status='active') OR c.tray_cycle_id=?)""",
                (str(tray), cycle, cycle)).fetchone()[0]
