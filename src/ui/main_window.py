from dataclasses import replace
from datetime import datetime
from hmac import compare_digest
import json
import logging
import os
from pathlib import Path
import sqlite3
from statistics import median

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QInputDialog, QLineEdit,
                             QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                             QSplitter, QVBoxLayout, QWidget)

from src.algo.fft_asd import Calibration
from src.algo.nmb1140_fault import Baseline
from src.algo.spectrum_csv import write_compact_spectrum_csv, write_spectrum_csv
from src.algo.v34_engine import evaluate
from src.algo.v34_params import ExperimentProfile, SPECKLE_POLICIES, V34Params
from src.daq.t7_driver import device_settings
from src.plc.fins_automation import AutoSetup
from src.storage.csv_exporter import write_records, write_snapshot
from src.storage.excel_exporter import export_history
from src.storage.sqlite_repo import Repository, RunIdentity, file_prefix
from src.storage.station_records import StationRecords
from src.storage.traceability import Traceability, legacy_profile_path, load_traceability
from src.workers.live_station import LiveStation
from .eng_view import EngineeringView
from .diagnostic_dialog import DiagnosticDialog
from .experiment_panel import ExperimentPanel
from .focus_dialog import FocusDialog
from .prod_view import ProductionView, frame, label

LOGGER = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    traceability_status = pyqtSignal(str)

    def __init__(self, root, config, database=None, *, live_factory=LiveStation, traceability_config=None):
        super().__init__()
        self.root = Path(root)
        self.config = config
        self.daq = daq = device_settings(config["labjack_t7"])
        self.cal_path = self.root / "config" / daq["calibration_file"]
        calibration = Calibration(**json.loads(self.cal_path.read_text(encoding="utf-8")))
        calibration.scale()
        baseline = Baseline.load(self.root / "config/nmb1140_baseline.json")
        storage = config["storage"]
        self.repo = Repository(database or self.root / storage["sqlite_path"])
        self.traceability = (Traceability(self.repo, traceability_config, self.traceability_status.emit)
                             if traceability_config is not None else None)
        self.records = StationRecords(self.repo, self.root, storage, self.traceability)
        self.live = live_factory(config, daq, calibration, self.records, self)
        self.closing = self.manual_active = self.manual_stopping = False
        self.focus_active = False
        self.engineering_unlocked = False
        self.experiment_path = self.root / "config/v34_params.json"
        try:
            self.records.experiment = ExperimentProfile.load(self.experiment_path)
        except (OSError, ValueError, TypeError) as exc:
            LOGGER.warning("判定配置无效，使用出厂 V3.4 参数：%s", exc)
        self.manual_tray_edited = False
        self.live_state = None
        self.view_batch = None
        self.capture_row = None
        self.mapping_message = "跑合映射 · 待配置"
        self.view_mark = self.repo.last_id()
        self.recent, self.history = [], []
        self.product_path = self.root / "config/products.json"
        self.preferences_path = self.repo.path.parent / "operator_settings.json"
        self.products = self.load_products()
        preferences = self.load_preferences()
        self.product = preferences.get("model", "")
        if self.product not in self.products:
            self.product = self.products[0] if self.products else ""

        self.setWindowTitle("频谱分析系统 · V3.4")
        self.resize(1130, 760)
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        controls = frame("toolbar")
        toolbars = QVBoxLayout(controls)
        header = QHBoxLayout()
        header.addWidget(label("频谱分析系统 · V3.4", "heading"))
        header.addWidget(label(config["station"]["station_id"], "small"))
        header.addStretch()
        self.choose_product_button = self.action(header, "选择产品", self.choose_product)
        self.edit_product_button = self.action(header, "设置产品", self.edit_products)
        self.engineering_button = self.action(header, "工艺分析", self.toggle_engineering)
        self.engineering_button.setCheckable(True)
        self.action(header, "实时对焦", self.open_focus)
        self.settings_button = self.action(header, "系统设置", self.open_settings)
        self.action(header, "帮助", self.show_help)
        self.action(header, "退出", self.close)
        toolbars.addLayout(header)

        fields = QHBoxLayout()
        fields.addWidget(label("型号"))
        self.product_label = label(self.product or "未选择", "heading")
        fields.addWidget(self.product_label)
        self.operator_input = self.field(fields, "操作员", "可选", 40)
        self.operator_input.setText(str(preferences.get("operator", "")))
        self.operator_input.editingFinished.connect(self.save_preferences)
        self.tray_input = self.field(fields, "托盘编号", "PLC / 手动输入", 40)
        self.tray_input.textEdited.connect(self.mark_manual_tray)
        self.tray_input.editingFinished.connect(self.refresh_mapping_status)
        self.live_position = label("电机编号 —")
        fields.addWidget(self.live_position)
        self.serial_input = self.field(fields, "产品 SN", "手动采集时可输入", 80)
        toolbars.addLayout(fields)

        acquisition = QHBoxLayout()
        self.manual_button = self.action(acquisition, "手动采集", self.toggle_manual)
        self.automatic = self.action(acquisition, "进入自动化", self.toggle_auto)
        self.retry_button = self.action(acquisition, "重测当前点位", self.live.retry_current)
        self.retry_button.setEnabled(False)
        channel = f"AIN{daq['ain_channel']}"
        self.daq_status = label("T7 连接中", "small")
        acquisition.addWidget(self.daq_status)
        acquisition.addWidget(label(f"{channel} · 100 kSPS · FFT 25.6 kHz", "small"))
        acquisition.addStretch()
        self.leds = {}
        for name in ("PLC", "到位", "采集", "完成", "故障"):
            self.leds[name] = label(f"○ {name}", "small")
            acquisition.addWidget(self.leds[name])
        toolbars.addLayout(acquisition)

        files = QHBoxLayout()
        self.archive_spectrum = QCheckBox("自动保存精简时域 / FFT")
        self.archive_spectrum.setChecked(bool(preferences.get("archive", storage["auto_archive_raw"])))
        self.archive_spectrum.setToolTip(
            "勾选后长期保存时域和 FFT CSV。3 秒时域共 300 点，FFT 保存 1 Hz 单列 ASD。\n"
            f"文件名以产品 SN 开头，保存目录 {self.repo.sn_dir}")
        self.archive_spectrum.toggled.connect(self.save_preferences)
        files.addWidget(self.archive_spectrum)
        files.addStretch()
        self.save_records_button = self.action(files, "保存检测记录", self.save_records)
        self.snapshot_button = self.action(files, "导出当前波形/频谱", self.export_snapshot)
        self.snapshot_button.setToolTip("时域每 10 ms 导出一点，3 秒共 300 点。")
        self.spectrum_button = self.action(files, "导出原始频谱", self.export_spectrum)
        self.clear_records_button = self.action(files, "清空记录", self.clear_records)
        toolbars.addLayout(files)
        outer.addWidget(controls)

        split = self.splitter = QSplitter(Qt.Orientation.Vertical)
        split.setObjectName("measurementSplit")
        split.setHandleWidth(8)
        self.eng = EngineeringView(calibration, baseline, daq)
        self.experiment_panel = ExperimentPanel(self.records.experiment)
        self.eng.tabs.addTab(self.experiment_panel, "判定参数")
        self.calibration_tab = self.eng.tabs.indexOf(self.eng.save_calibration_button.parentWidget())
        self.eng.tabs.setTabVisible(self.calibration_tab, False)
        self.eng.tabs.hide()
        split.addWidget(self.eng)
        self.prod = ProductionView()
        split.addWidget(self.prod)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        # Qt normalizes these weights to the available height and keeps the divider draggable.
        split.setSizes([520, 480])
        split.handle(1).setToolTip("拖动调整图表与测试记录的高度")
        outer.addWidget(split, 1)

        activity = QHBoxLayout()
        self.health = label("近 20 台 FH 中位 —", "small")
        activity.addWidget(self.health)
        self.mes_status = label("MES · 待连接" if self.traceability else "MES · 未启用", "small")
        activity.addWidget(self.mes_status)
        self.mapping_status = label(self.mapping_message, "small")
        activity.addWidget(self.mapping_status)
        activity.addStretch()
        self.action(activity, "打开归档", self.open_archive).setToolTip(str(self.repo.sn_dir))
        self.diagnostic_button = self.action(activity, "诊断波形", self.open_diagnostic_waveform)
        self.mapping_setup_button = self.action(activity, "映射设置", self.choose_legacy_config)
        self.process_log = QPlainTextEdit(readOnly=True)
        self.process_log.setMaximumBlockCount(200)
        self.process_log.setMaximumHeight(125)
        self.process_log.hide()
        log_button = QPushButton("运行日志", checkable=True)
        log_button.toggled.connect(self.process_log.setVisible)
        activity.addWidget(log_button)
        outer.addLayout(activity)
        outer.addWidget(self.process_log)

        self.eng.export_requested.connect(self.export_history)
        self.eng.filter_changed.connect(self.refresh_history)
        self.prod.log.cellDoubleClicked.connect(lambda row, _: self.playback(self.recent[row]))
        self.eng.records.cellDoubleClicked.connect(lambda row, _: self.playback(self.history[row]))
        self.eng.save_calibration.connect(self.save_calibration)
        self.live.updated.connect(self.update_live)
        self.live.completed.connect(self.show_outcome)
        self.live.manual_captured.connect(self.show_outcome)
        self.live.manual_stopped.connect(self.manual_finished)
        self.focus_dialog = FocusDialog(self, config["algorithm_v34"]["station_fh_warn_median"])
        self.focus_dialog.start.clicked.connect(self.start_focus)
        self.focus_dialog.stop.clicked.connect(self.stop_focus)
        self.focus_dialog.finished.connect(self.stop_focus)
        self.live.focus_reading.connect(self.show_focus_reading)
        self.live.focus_stopped.connect(self.focus_finished)
        self.experiment_panel.save_requested.connect(self.save_experiment_profile)
        self.experiment_panel.activate_requested.connect(self.activate_production_profile)
        self.experiment_panel.reset_requested.connect(self.restore_factory_profile)
        self.experiment_panel.unlock_requested.connect(self.engineering_authorized)
        self.live.preview.connect(self.update_preview)
        self.live.retrying.connect(self.show_retry)
        self.refresh()
        if self.traceability is not None:
            self.traceability_status.connect(self.show_traceability_status)
            self.traceability.start()
        self.live.start()

    def show_traceability_status(self, message):
        if message.startswith("MES"):
            self.mes_status.setText(message.split(" · ", 2)[0])
            self.mes_status.setToolTip(message)
        elif message.startswith("跑合映射"):
            self.mapping_message = message
            self.refresh_mapping_status()
        self.append_log(message)

    def refresh_mapping_status(self):
        if self.traceability is None:
            return
        message = self.mapping_message
        tray = self.tray_input.text().strip()
        try:
            cycle = self.repo.mapping_cycle(self.view_batch) if self.view_batch is not None else None
            count = self.traceability.mapping.mapped_count(tray, cycle) if tray else 0
        except sqlite3.Error as exc:
            self.mapping_status.setToolTip(f"映射库暂时无法读取 · {exc}")
            return
        if self.traceability.listener is not None and tray:
            limit = self.config["plc_fins"]["positions_per_tray"]
            self.mapping_status.setText(f"跑合映射 TCP {self.traceability.listener.port} · 托盘 {tray} · SN {count}/{limit}")
        else:
            self.mapping_status.setText(" · ".join(message.split(" · ", 2)[:2]))
        self.mapping_status.setToolTip(message)

    def choose_legacy_config(self):
        if self.traceability is None or self.manual_active or self.automatic_active:
            return
        current = self.traceability.config.get("legacy_config_source")
        selected, _ = QFileDialog.getOpenFileName(
            self, "选择旧频谱程序的原始 config.json", str(current or self.root.parent), "JSON (*.json)")
        if not selected:
            return
        try:
            settings = load_traceability(self.root, self.config.get("traceability", {}),
                                         explicit_path=Path(selected))
            if not settings["mapping_api"].get("enabled") or not str(settings["mapping_api"].get("token") or "").strip():
                raise ValueError("所选配置未启用跑合映射接收，或缺少接收令牌")
            old_path = Path(settings["database_path"])
            if not old_path.is_file():
                raise ValueError(f"没有找到旧程序的绑定数据库：{old_path}。请选择原安装目录的 config.json。")
            self.write_json(legacy_profile_path(self.root, self.config), {"legacy_config": str(Path(selected).resolve())})
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            QMessageBox.warning(self, "映射配置无效", str(exc))
            return
        self.append_log("已记住旧频谱配置，重启后使用同一个托盘绑定库和 MES 待传队列")
        QMessageBox.information(self, "映射配置已保存", "重启频谱程序后启用。跑合工位会自动重试原有待同步绑定。")

    @staticmethod
    def action(layout, title, callback):
        button = QPushButton(title)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    @staticmethod
    def field(layout, name, placeholder, length):
        layout.addWidget(label(name))
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        field.setMaxLength(length)
        layout.addWidget(field, 1)
        return field

    def append_log(self, message):
        self.process_log.appendPlainText(f"{datetime.now():%H:%M:%S}  {message}")
        LOGGER.info("%s", message)

    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)

    def load_products(self):
        if not self.product_path.exists():
            return ["C68"]
        data = json.loads(self.product_path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not all(isinstance(name, str) and name.strip() for name in data):
            raise ValueError("products.json 必须是产品型号列表")
        return data

    def load_preferences(self):
        if self.preferences_path.is_file():
            try:
                data = json.loads(self.preferences_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (ValueError, OSError) as exc:
                LOGGER.warning("无法读取操作员设置：%s", exc)
        return {}

    def save_preferences(self):
        try:
            self.write_json(self.preferences_path,
                            dict(model=self.product, operator=self.operator_input.text().strip(),
                                 archive=self.archive_spectrum.isChecked()))
        except OSError as exc:
            self.statusBar().showMessage(f"操作员设置保存失败 · {exc}", 5000)
            LOGGER.warning("操作员设置保存失败：%s", exc)

    def choose_product(self):
        if not self.products:
            self.edit_products()
            return
        current = self.products.index(self.product) if self.product in self.products else 0
        name, accepted = QInputDialog.getItem(self, "选择产品", "产品型号", self.products, current, False)
        if accepted:
            self.product = name
            self.product_label.setText(name)
            self.save_preferences()

    def edit_products(self):
        value, accepted = QInputDialog.getMultiLineText(
            self, "设置产品", "每行一个产品型号，用于检测记录。", "\n".join(self.products))
        if not accepted:
            return
        products = list(dict.fromkeys(name.strip() for name in value.splitlines() if name.strip()))
        if not products or "未选择" in products or any(len(name) > 60 for name in products):
            QMessageBox.warning(self, "型号无效", "至少保留一个有效型号，每个型号最多 60 字。")
            return
        try:
            self.write_json(self.product_path, products)
        except OSError as exc:
            QMessageBox.warning(self, "保存型号失败", str(exc))
            return
        self.products = products
        if self.product not in products:
            self.product = products[0]
        self.product_label.setText(self.product)
        self.save_preferences()

    def toggle_engineering(self, enabled):
        if not enabled:
            self.engineering_unlocked = False
            self.eng.tabs.setTabVisible(self.calibration_tab, False)
            self.experiment_panel.apply_profile(self.records.experiment)
        self.eng.tabs.setVisible(enabled)
        self.update_controls()

    def open_settings(self):
        if not self.configuration_idle():
            return
        self.engineering_button.setChecked(True)
        self.toggle_engineering(True)
        self.eng.tabs.setTabVisible(self.calibration_tab, True)
        self.eng.tabs.setCurrentIndex(self.calibration_tab)

    def open_focus(self):
        if self.automatic_active or self.manual_active:
            QMessageBox.information(self, "实时对焦", "请先退出自动化或停止手动采集，再开始对焦。")
            return
        self.focus_dialog.show()
        self.focus_dialog.raise_()

    def start_focus(self):
        if self.closing or self.automatic_active or self.manual_active or self.focus_active:
            self.focus_dialog.set_status("请先停止当前采集或退出自动化")
            return
        if not self.live_state or not self.live_state.device_ready or not self.live.start_focus():
            self.focus_dialog.set_status("等待 LabJack 就绪")
            return
        self.focus_active = True
        self.focus_dialog.set_running(True)
        self.focus_dialog.set_status("正在收集首个 3 秒窗口")
        self.update_controls()

    def stop_focus(self):
        if self.focus_active:
            self.focus_dialog.stop.setEnabled(False)
            self.live.stop_focus()

    def focus_finished(self, error):
        self.focus_active = False
        self.focus_dialog.set_running(False)
        self.focus_dialog.set_status(error or "对焦已停止", "#fb7185" if error else "#94a3b8")
        self.update_controls()

    def show_focus_reading(self, fm, fh):
        if self.focus_active:
            self.focus_dialog.update_reading(fm, fh, self.records.experiment.production_params)

    def engineering_authorized(self):
        if not self.configuration_idle():
            QMessageBox.information(self, "采集中", "请先停止采集或退出自动化，再修改工艺设置。")
            return False
        if self.engineering_unlocked:
            return True
        password = os.getenv("SPECTRUM_ENGINEERING_PASSWORD", "")
        if not password:
            QMessageBox.warning(self, "工艺设置", "请先在工控机配置 SPECTRUM_ENGINEERING_PASSWORD 工艺口令。")
            return False
        supplied, confirmed = QInputDialog.getText(self, "工艺设置", "工艺口令", QLineEdit.EchoMode.Password)
        if confirmed and compare_digest(password.encode(), supplied.encode()):
            self.engineering_unlocked = True
            self.eng.tabs.setTabVisible(self.calibration_tab, True)
            self.update_controls()
            return True
        if confirmed:
            QMessageBox.warning(self, "工艺设置", "工艺口令错误")
        return False

    def save_experiment_profile(self, profile):
        if not self.engineering_authorized():
            return
        self.save_v34_profile(replace(profile, production_params=self.records.experiment.production_params))

    def activate_production_profile(self, profile):
        if not self.engineering_authorized():
            return
        params = profile.params
        policy = SPECKLE_POLICIES[params.speckle_retry_fail_policy]
        message = f"确认从下一次测试应用 {params.revision()}？\n复测仍高散斑时：{policy}。"
        if params.speckle_retry_fail_policy == "RET_ALARM":
            message += "\nRET 保持 PLC 原点位，等待重测，直到得到终结判定。"
        if QMessageBox.question(self, "启用生产判定参数", message,
                                defaultButton=QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.save_v34_profile(replace(profile, production_params=params))

    def restore_factory_profile(self):
        if not self.engineering_authorized():
            return
        if QMessageBox.question(self, "恢复出厂冻结值", "恢复生产 V3.4 冻结参数并关闭旁路试验？",
                                defaultButton=QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.save_v34_profile(ExperimentProfile())

    def save_v34_profile(self, profile):
        try:
            self.write_json(self.experiment_path, json.loads(profile.snapshot()))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "判定配置保存失败", str(exc))
            return
        self.records.experiment = profile
        self.experiment_panel.apply_profile(profile)
        self.append_log(f"生产参数 · {profile.production_params.revision()} · "
                        f"旁路试验 · {profile.revision() if profile.enabled else '已关闭'}")

    def show_help(self):
        QMessageBox.information(
            self, "操作帮助",
            "手动采集使用 T7 连续读取，每 3 秒生成一条完整记录。\n"
            "进入自动化后，由 PLC 到位信号启动检测，整托完成后自动保存 CSV。\n"
            "每次测试的数据按 SN 自动保存，勾选后长期保存精简时域和 FFT。\n"
            "自动保存和手动导出的时域均为 3 秒 300 点。\n"
            "自动化中光路异常、未启转或偏速、临界预警、高散斑会按条件原位重测。"
            "重测后按当前判定参数处置。结果为 RET 时继续等待原点位重测。\n"
            "双击记录可查看已保存的波形和频谱。")

    def save_calibration(self, values):
        if not self.configuration_idle():
            QMessageBox.information(self, "采集中", "请先停止采集或退出自动化，再保存硬件标定。")
            return
        try:
            calibration = Calibration(**values)
            calibration.scale()
            self.write_json(self.cal_path, values)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "标定保存失败", str(exc))
            return
        self.live.calibration = calibration
        self.statusBar().showMessage("标定已保存，下次采集生效", 5000)

    @property
    def automatic_active(self):
        return self.live.auto_setup is not None or bool(self.live_state and self.live_state.armed)

    def configuration_idle(self):
        return not (self.manual_active or self.focus_active or self.automatic_active or self.closing)

    def update_controls(self):
        auto = self.automatic_active
        idle = self.configuration_idle()
        state = self.live_state
        plc = state.plc if state else None
        t7_ready = state is not None and state.device_ready
        self.manual_button.setEnabled(not self.closing and
                                      ((self.manual_active and not self.manual_stopping) or (idle and t7_ready)))
        self.manual_button.setText("正在停止…" if self.manual_stopping else
                                   "停止采集" if self.manual_active else "手动采集")
        self.automatic.setText("退出自动化" if auto else "进入自动化")
        self.automatic.setEnabled(not self.closing and (
            self.live.auto_setup is not None or (idle and t7_ready and plc is not None and not plc.fault
                                                 and not plc.complete)))
        self.retry_button.setEnabled(bool(not self.closing and state and state.retry_ready))
        for widget in (self.choose_product_button, self.edit_product_button, self.operator_input, self.tray_input,
                       self.serial_input, self.archive_spectrum, self.settings_button, self.prod.log, self.eng.records):
            widget.setEnabled(idle)
        self.eng.save_calibration_button.setEnabled(idle)
        self.experiment_panel.set_access(idle=idle, unlocked=self.engineering_unlocked)
        self.mapping_setup_button.setEnabled(idle and self.traceability is not None)
        self.diagnostic_button.setEnabled(idle and self.records.diagnostics is not None
                                          and bool(self.capture_row or self.recent))
        self.save_records_button.setEnabled(idle and bool(self.recent))
        self.clear_records_button.setEnabled(idle and bool(self.recent or self.tray_input.text().strip()))
        self.snapshot_button.setEnabled(idle and self.eng.last is not None)
        self.spectrum_button.setEnabled(idle and self.eng.last is not None)

    def mark_manual_tray(self, text):
        self.manual_tray_edited = bool(text.strip())
        self.update_controls()

    def toggle_manual(self):
        if self.focus_active:
            return
        if self.manual_active:
            self.manual_stopping = True
            self.live.stop_manual()
        elif not self.automatic_active and self.live_state and self.live_state.device_ready:
            tray = self.tray_input.text().strip()
            plc = self.live_state.plc
            limit = self.config["plc_fins"]["positions_per_tray"]
            position = plc.position if plc and tray == str(plc.tray) and 1 <= plc.position <= limit else None
            identity = RunIdentity(self.product, self.operator_input.text().strip(), tray,
                                   position, self.serial_input.text().strip())
            if self.live.start_manual(identity, self.archive_spectrum.isChecked()):
                if self.view_batch is not None:
                    self.view_batch = None
                    self.view_mark = self.repo.last_id()
                self.manual_active = True
                self.prod.paint_verdict("BUSY", "手动采集中 · 每 3 秒记录一次")
                self.append_log("开始手动采集")
                self.refresh()
        self.update_controls()

    def manual_finished(self, error):
        self.manual_active = self.manual_stopping = False
        self.eng.set_zoom()
        if error:
            message = f"手动采集已停止 · {error}"
            self.prod.paint_verdict("RET", message)
        else:
            message = "手动采集已停止"
        self.append_log(message)
        self.statusBar().showMessage(message)
        self.update_controls()

    def toggle_auto(self):
        if self.manual_active or self.focus_active:
            return
        if self.live.auto_setup is not None:
            self.live.set_armed(None)
            self.append_log("操作员退出自动化")
        else:
            if not self.product:
                QMessageBox.warning(self, "选择产品", "请先选择本次测试的产品型号。")
                return
            state = self.live_state
            if not state or not state.device_ready or not state.plc or state.plc.fault or state.plc.complete:
                return
            plc = state.plc
            try:
                batch = self.repo.open_batch(plc.tray) if plc.tray > 0 else None
            except sqlite3.Error as exc:
                QMessageBox.warning(self, "读取托盘断点失败", str(exc))
                return
            interruption = None
            limit = self.config["plc_fins"]["positions_per_tray"]
            if (batch is not None and batch.model == self.product and batch.pending is not None
                    and batch.pending < limit and plc.at_position(batch.tray, batch.pending + 1)):
                answer = QMessageBox.question(
                    self, "确认从当前点位继续",
                    f"托盘 {plc.tray} 的 {batch.pending} 号检测中断，PLC 报告 {plc.position} 号已到位。\n\n"
                    f"选择「是」将把 {batch.pending} 号登记为中断未测，并从 {plc.position} 号开始。"
                    f"如需补测 {batch.pending} 号，请选「否」，待该点重新到位后进入自动化。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
                interruption = (batch.id, batch.pending)
            self.manual_tray_edited = False
            self.tray_input.setText(str(plc.tray) if plc.tray else "")
            setup = AutoSetup(self.product, self.operator_input.text().strip(), self.archive_spectrum.isChecked(),
                              confirmed_interruption=interruption)
            if self.live.set_armed(setup):
                self.view_batch = None
                self.view_mark = self.repo.last_id()
                self.prod.paint_verdict("WAIT", "等待 PLC 点位到位")
                self.append_log("进入自动化")
                self.refresh()
        self.update_controls()

    def update_live(self, state):
        previous, self.live_state = self.live_state, state
        plc = state.plc
        self.focus_dialog.set_location(plc)
        if self.traceability is not None:
            self.traceability.state = (
                bool(plc and state.device_ready), "running" if state.running or self.manual_active else "idle",
                {"plc_connected": plc is not None, "labjack_connected": state.device_ready,
                 "operator_mode": "V3.4", "plc_heartbeat_stale": state.heartbeat_stale},
            )
        self.daq_status.setText("T7 已连接" if state.device_ready else "T7 待连接")
        self.daq_status.setToolTip(state.device)
        if plc is None:
            self.live_position.setText("电机编号 —")
        else:
            self.live_position.setText(f"电机编号 {plc.position or '—'}")
            if not self.manual_active and (state.armed or
                                           (not self.tray_input.hasFocus() and not self.manual_tray_edited)):
                self.tray_input.setText(str(plc.tray) if plc.tray else "")
        states = (plc is not None, bool(plc and plc.ready), state.running or self.manual_active,
                  state.done, bool(state.faulted or (plc and plc.fault)))
        for (name, widget), active in zip(self.leds.items(), states, strict=True):
            color = "#34d399" if active else "#64748b"
            if (name == "PLC" and state.heartbeat_stale) or (name == "故障" and state.paused):
                color = "#fbbf24"
            if name == "故障" and active:
                color = "#fb7185"
            widget.setText(f"{'●' if active else '○'} {name}")
            widget.setStyleSheet(f"color:{color};font-weight:600")
        if state.armed and state.batch_id != self.view_batch:
            self.view_batch = state.batch_id
            self.view_mark = self.repo.last_id()
            self.refresh()
        if previous is None or (previous.plc and previous.plc.tray) != (plc and plc.tray) or previous.batch_id != state.batch_id:
            self.refresh_mapping_status()
        if state.armed or self.view_batch is not None:
            limit = self.config["plc_fins"]["positions_per_tray"]
            progress = f"频谱完成 {state.tested}   跑合跳过 {state.skipped}"
            if state.interrupted:
                progress += f"   中断未测 {state.interrupted}"
            self.prod.progress.setText(f"{progress}   托盘共 {limit}")

        note = state.note or "手动采集 / 进入自动化"
        if state.faulted and (not previous or not previous.faulted) and not self.manual_active:
            self.prod.paint_verdict("RET", note)
        elif state.retry_ready and (not previous or not previous.retry_ready):
            self.prod.paint_verdict("RET", note)
        elif state.running and (not previous or not previous.running):
            self.prod.paint_verdict("BUSY", note)
        if note and (not previous or previous.note != state.note):
            self.process_log.appendPlainText(f"{datetime.now():%H:%M:%S}  {note}")
        if state.saved_path and (not previous or previous.saved_path != state.saved_path):
            self.process_log.appendPlainText(f"整托报告已保存至 {state.saved_path}")

        if self.manual_active:
            note = "正在停止手动采集" if self.manual_stopping else "手动采集中 · 每 3 秒记录一次"
        if state.heartbeat_stale:
            note += " · PLC 心跳未变化"
        if not state.device_ready:
            note += f" · {state.device}"
        self.statusBar().showMessage(note)
        self.update_controls()

    def update_preview(self, preview):
        if (self.manual_active and not self.manual_stopping) or self.live.auto_setup is not None:
            self.eng.update_preview(preview)

    def show_retry(self, reason):
        if self.live.auto_setup is not None:
            message = f"{reason} · 原位重测（第 2 次采集）"
            self.prod.paint_verdict("BUSY", message)
            self.append_log(message)

    def show_outcome(self, source, detail, outcome):
        row = self.repo.run(outcome.run_id) if outcome.run_id is not None else None
        if outcome.result is not None:
            self.eng.update_capture(outcome.capture, outcome.result,
                                    saved_metrics=json.loads(row["metrics"]) if row else None)
            self.capture_row = row
        self.prod.show_result(outcome, detail)
        self.append_log(f"{outcome.output} · {source} · {outcome.attempts} 次采集 · {detail}")
        if row and row["file_prefix"]:
            self.append_log(f"本地归档 · {self.repo.archive_path(row['file_prefix'], '测试数据')}")
        self.refresh()

    def closeEvent(self, event):
        if self.live.isRunning():
            event.ignore()
            if not self.closing:
                self.closing = True
                self.centralWidget().setEnabled(False)
                self.live.finished.connect(self.close)
                self.live.shutdown()
            return
        if self.traceability is not None:
            self.traceability.stop()
        self.records.close()
        super().closeEvent(event)

    def batch_rows(self, limit=None):
        if self.view_batch is not None:
            return self.repo.rows(limit=limit, batch_id=self.view_batch)
        return self.repo.rows(limit=limit, after_id=self.view_mark)

    def refresh(self):
        self.recent = list(reversed(self.batch_rows(limit=300)))
        self.prod.refresh(self.recent, self.repo.shift_stats())
        floors = [metrics["FH"] for row in self.repo.rows(limit=20, mode="production")
                  if "FH" in (metrics := json.loads(row["metrics"]))]
        level = median(floors) if floors else None
        self.health.setText("近 20 台 FH 中位 " + (f"{level:.2f}" if level is not None else "—"))
        warn = level is not None and level >= self.config["algorithm_v34"]["station_fh_warn_median"]
        self.health.setStyleSheet("color:" + ("#fbbf24" if warn else "#94a3b8"))
        self.refresh_history()
        self.update_controls()

    def refresh_history(self):
        self.history = self.history_rows(limit=200)
        self.eng.refresh_history(self.history)

    def history_rows(self, limit=None):
        after, before = self.eng.history_dates()
        output = "" if self.eng.filter.currentIndex() == 0 else self.eng.filter.currentText()
        return self.repo.rows(output, limit, after, before)

    def playback(self, row):
        try:
            capture = self.repo.capture(row)
            if capture is None:
                self.statusBar().showMessage("这条记录没有保存原始数据", 5000)
                return
            metrics = json.loads(row["metrics"])
            settings = metrics.get("production_settings")
            params = V34Params(**json.loads(settings)) if settings else V34Params()
            result = None if capture.compact_spectrum else evaluate(capture.spectrum, params)
            self.eng.update_capture(capture, result, saved_metrics=metrics)
            self.capture_row = row
            self.update_controls()
            self.statusBar().showMessage(f"历史记录 · {row['source']}", 5000)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "历史波形读取失败", str(exc))

    def clear_records(self):
        tray = self.tray_input.text().strip()
        try:
            batch = self.repo.open_batch(int(tray)) if tray.isdecimal() else None
            if batch is not None:
                response = QMessageBox.question(
                    self, "清空自动化断点",
                    f"清空托盘 {batch.tray}（{batch.model}）的自动化断点？\n"
                    "再次进入自动化时将从 PLC 首个到位点重新检测。已保存的历史记录可以继续查询。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)
                if response != QMessageBox.StandardButton.Yes:
                    return
                self.repo.finish_batch(batch.id, datetime.now().isoformat(timespec="seconds"), discarded=True)
        except (ValueError, sqlite3.Error, OverflowError) as exc:
            QMessageBox.warning(self, "清空记录失败", str(exc))
            return
        self.view_batch = None
        self.view_mark = self.repo.last_id()
        self.prod.progress.clear()
        self.refresh()
        self.append_log("当前流水已清空")

    def open_archive(self):
        row = self.capture_row or next(iter(self.repo.rows(limit=1)), None)
        folder = self.repo.sn_dir
        if row and row["file_prefix"]:
            folder = self.repo.archived_file(row, "测试数据").parent
        if not folder.is_dir():
            self.statusBar().showMessage(f"尚无按 SN 保存的文件 · {folder}", 6000)
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve()))):
            self.statusBar().showMessage(f"无法打开归档目录 · {folder}", 6000)

    def open_diagnostic_waveform(self):
        archive = self.records.diagnostics
        row = self.capture_row or next(iter(self.repo.rows(limit=1)), None)
        if archive is None or row is None or not row["file_prefix"]:
            return
        short, bundle = archive.short_path(row), archive.full_bundle(row)
        if not short.is_file() and bundle is None:
            self.statusBar().showMessage("诊断波形尚未保存或已超出保留期限", 5000)
            return
        DiagnosticDialog(self, row, short, bundle).exec()

    @staticmethod
    def export_name(row, kind):
        if row is None:
            return f"{kind}.csv"
        prefix = row["file_prefix"] or file_prefix(row["serial"], datetime.fromisoformat(row["time"]), row["id"])
        return f"{Path(prefix).name}_{kind}.csv"

    def save_csv(self, title, filename, write):
        path, _ = QFileDialog.getSaveFileName(self, title, filename, "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            write(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "CSV 保存失败", str(exc))
            return
        self.statusBar().showMessage("已保存 " + path, 5000)

    def save_records(self):
        rows = self.batch_rows()
        if rows:
            serials = {row["serial"] for row in rows}
            row = rows[0] if len(serials) == 1 else None
            filename = self.export_name(row, "检测记录" if row else "检测汇总")
            self.save_csv("保存检测记录", filename, lambda path: write_records(path, reversed(rows)))

    def export_snapshot(self):
        if self.eng.last is not None:
            capture, _ = self.eng.last
            filename = self.export_name(self.capture_row, "导出波形频谱")
            self.save_csv("导出当前波形/频谱", filename, lambda path: write_snapshot(path, capture))

    def export_spectrum(self):
        if self.eng.last is not None:
            capture, _ = self.eng.last
            write = write_compact_spectrum_csv if capture.compact_spectrum else write_spectrum_csv
            filename = self.export_name(self.capture_row, "导出频谱")
            self.save_csv("导出原始频谱", filename, lambda path: write(path, capture.spectrum))

    def export_history(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出历史记录", "V3.4_FINS.xlsx", "Excel (*.xlsx)")
        if path:
            try:
                export_history(path, self.history_rows())
            except OSError as exc:
                QMessageBox.warning(self, "导出失败", str(exc))
            else:
                self.statusBar().showMessage("已导出 " + path, 5000)
