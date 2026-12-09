import argparse
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sqlite3
import sys

import yaml


def main():
    parser = argparse.ArgumentParser(description="单工位 V3.4 激光频谱测试")
    parser.add_argument("--windowed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--legacy-config", type=Path, help="旧频谱程序 config.json 的路径")
    parser.add_argument("--check-hardware", action="store_true", help="只读检查 PLC 和 LabJack 连接")
    parser.add_argument("--daq", choices=("legacy_usb", "laser_ethernet"),
                        help="选择实机 LabJack 的接线配置")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        config = yaml.safe_load((root / "config/settings.yaml").read_text(encoding="utf-8"))
        if args.daq:
            config["labjack_t7"]["live_profile"] = args.daq
        if args.check_hardware:
            return check_hardware(config)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        print(f"无法读取工位配置 · {exc}", file=sys.stderr)
        return 1

    from PyQt6.QtCore import QLockFile
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from src.ui.main_window import MainWindow
    from src.storage.traceability import legacy_profile_path, load_traceability

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet((root / "src/ui/theme_dark.qss").read_text(encoding="utf-8"))
    try:
        lock_dir = (root / config["storage"]["sqlite_path"]).parent
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(lock_dir / "station.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock():
            QMessageBox.warning(None, "上位机已运行", "请先关闭正在使用此目录的 V3.4 上位机。")
            return 1
        logs = root / "logs"
        logs.mkdir(exist_ok=True)
        handler = RotatingFileHandler(logs / "station.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        logging.basicConfig(level=logging.INFO, handlers=[handler],
                            format="%(asctime)s %(levelname)s %(message)s")
        trace_settings = dict(config.get("traceability", {}))
        explicit = args.legacy_config.resolve() if args.legacy_config else None
        trace = load_traceability(root, trace_settings, profile_path=legacy_profile_path(root, config),
                                  explicit_path=explicit)
        window = MainWindow(root, config, traceability_config=trace)
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        logging.getLogger(__name__).exception("启动失败")
        QMessageBox.critical(None, "频谱上位机启动失败", str(exc))
        return 1
    area = app.primaryScreen().availableGeometry()
    window.resize(min(window.width(), area.width()), min(window.height(), area.height()-40))
    window.show()
    return app.exec()


def check_hardware(config):
    from concurrent.futures import ThreadPoolExecutor
    from src.daq.t7_driver import T7Driver, device_settings
    from src.plc.fins_automation import LegacyFins
    from src.plc.fins_udp import FinsUdpClient

    plc_cfg = config["plc_fins"]
    daq_cfg = device_settings(config["labjack_t7"])

    def read_plc():
        with FinsUdpClient.from_config(plc_cfg) as client:
            state = LegacyFins(client, plc_cfg).read()
        return (f"托盘 {state.tray}，点位 {state.position}，PLC 转速 {state.rpm} RPM，"
                f"状态字 0x{state.status:04X}，心跳 {state.heartbeat}")

    def read_t7():
        return T7Driver(daq_cfg).probe()

    ok = True
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = (
            (f"PLC {plc_cfg['host']}:{plc_cfg['port']}", pool.submit(read_plc)),
            (f"LabJack {daq_cfg['connection_type']} {daq_cfg['identifier']}", pool.submit(read_t7)),
        )
        for target, job in jobs:
            try:
                print(f"{target} · {job.result()}")
            except Exception as exc:
                ok = False
                print(f"{target} · 连接失败 · {exc}", file=sys.stderr)
    return int(not ok)
