"""兼容旧频谱数据库的托盘映射。"""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path


class ProductMappingNotFoundError(LookupError):
    pass


def local_timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class TraceabilityStore:
    def __init__(self, database_path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _connect(self, *, readonly=False):
        if readonly:
            uri = self.database_path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=0.25)
        else:
            connection = sqlite3.connect(str(self.database_path), timeout=5)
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
            if latest is not None and incoming == latest:
                raise ValueError("同一托盘存在不同批次号，但上料时间相同")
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
                       p.scanned_at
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
