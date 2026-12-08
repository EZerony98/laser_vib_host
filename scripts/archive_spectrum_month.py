"""Move one closed month of finished production CSVs to the station's data disk."""
import argparse
from datetime import date
from filecmp import cmp
from pathlib import Path
import shutil
import sqlite3

from PyQt6.QtCore import QLockFile
import yaml

from src.storage.sqlite_repo import Repository


def month_bounds(month):
    first = date.fromisoformat(f"{month}-01")
    end = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
    if end > date.today():
        raise ValueError("请选择已经结束的月份")
    return first.isoformat(), end.isoformat()


def ready_to_move(row):
    if row["mes_status"] is not None:
        return row["mes_status"] == "uploaded"
    return row["mode"] == "manual" or not row["serial"] or row["output"] == "RET"


def relocate(repo, row, folder):
    if row["archive_root"] and Path(row["archive_root"]) != folder:
        return False
    kinds = ["测试数据"]
    if row["raw_saved"]:
        kinds.append("原始时域")
    if row["spectrum_saved"]:
        kinds.append("原始FFT")
    paths = [(repo.archive_path(row["file_prefix"], kind),
              repo.archive_path(row["file_prefix"], kind, root=folder)) for kind in kinds]
    for source, target in paths:
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(folder) or resolved_target == source.resolve():
            raise OSError(f"目标目录引用站点原文件或超出归档目录 · {target}")
        if target.is_file():
            if source.is_file() and not cmp(source, target, shallow=False):
                raise OSError(f"目标文件与当前数据不一致 · {target}")
            if not source.is_file() and not row["archive_root"]:
                raise OSError(f"缺少可核对的原文件 · {source}")
        else:
            with source.open("rb") as data:
                repo.write_atomic(target, lambda stream: shutil.copyfileobj(data, stream))
            if not cmp(source, target, shallow=False):
                raise OSError(f"归档文件核对失败 · {target}")
    repo.set_archive_root(row["id"], folder)
    for source, _ in paths:
        source.unlink(missing_ok=True)
    return True


def archive_month(repo, month, destination, *, apply=False, report=print):
    start, end = month_bounds(month)
    destination = destination.resolve(strict=True)
    folder = (destination / month).resolve()
    if (not destination.is_dir() or not folder.is_relative_to(destination)
            or folder.is_relative_to(repo.sn_dir.resolve())):
        raise ValueError("请选择独立的站点归档目录")
    moved = skipped = failures = 0
    for row in repo.monthly_archive_rows(start, end):
        if not ready_to_move(row):
            skipped += 1
            continue
        try:
            if apply and not relocate(repo, row, folder):
                skipped += 1
                continue
        except (OSError, sqlite3.Error) as exc:
            failures += 1
            report(f"记录 {row['id']} · {exc}")
        else:
            moved += 1
    return moved, skipped, failures


def main():
    parser = argparse.ArgumentParser(description="归档已结束月份的检测数据 CSV")
    parser.add_argument("month", help="YYYY-MM")
    parser.add_argument("destination", type=Path, help="已存在的独立数据盘站点目录")
    parser.add_argument("--apply", action="store_true", help="执行迁移，默认仅统计候选")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        config = yaml.safe_load((root / "config/settings.yaml").read_text(encoding="utf-8"))
        database_path = root / config["storage"]["sqlite_path"]
        if not database_path.is_file():
            raise ValueError("找不到工位的检测数据库")
        lock = QLockFile(str(database_path.parent / "station.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock():
            raise ValueError("请退出频谱程序后再运行月度归档")
        try:
            moved, skipped, failures = archive_month(Repository(database_path), args.month, args.destination,
                                                   apply=args.apply)
        finally:
            lock.unlock()
    except (OSError, ValueError, sqlite3.Error, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(f"{'已归档' if args.apply else '可归档'} {moved} 条，跳过 {skipped} 条，失败 {failures} 条")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
