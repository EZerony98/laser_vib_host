import json
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QDate, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QMessageBox, QProgressBar, QPushButton, QSplitter,
                             QTabWidget, QVBoxLayout, QWidget)

from src.algo.fft_asd import SAMPLE_RATE
from src.algo.nmb1140_fault import markers
from src.algo.v34_engine import COMB, EXCLUDED, HIGH_A, HIGH_B, ODD, ULTRA
from src.algo.v34_params import FROZEN_V34
from src.algo.spectrum_csv import read_spectrum
from src.daq.base_driver import ac_signal
from .prod_view import fill_table, frame, label, table


class EngineeringView(QWidget):
    save_calibration = pyqtSignal(dict)
    export_requested = pyqtSignal()
    filter_changed = pyqtSignal()

    def __init__(self, calibration, baseline, daq):
        super().__init__()
        self.baseline = baseline
        self.last = None
        self.capture_metrics = {}
        self.comparison = None
        self.reset_frequency_range = True
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter()
        layout.addWidget(splitter)
        left = frame()
        panel = QVBoxLayout(left)
        panel.setContentsMargins(8, 6, 8, 6)
        channel = f"AIN{daq['ain_channel']}"
        plots = QHBoxLayout()
        wave_column = QVBoxLayout()
        fft_column = QVBoxLayout()
        plots.addLayout(wave_column, 1)
        plots.addLayout(fft_column, 1)
        bar = QHBoxLayout()
        bar.addWidget(label(f"时域波形 · {channel}", "heading"))
        bar.addStretch()
        self.zoom = self.button(bar, "局部 25 ms", self.set_zoom)
        self.zoom.setCheckable(True)
        wave_column.addLayout(bar)
        self.wave = self.plot(wave_column, "时间", "s", "振动", "mm/s²")
        self.stats = label("等待采集", "small")
        wave_column.addWidget(self.stats)
        self.set_zoom()
        heading = QHBoxLayout()
        heading.addWidget(label("频谱 ASD", "heading"))
        heading.addStretch()
        self.button(heading, "载入对比频谱", self.open_comparison)
        self.clear_reference = self.button(heading, "清除", self.clear_comparison)
        self.clear_reference.setEnabled(False)
        fft_column.addLayout(heading)
        self.fft = self.plot(fft_column, "频率", "Hz", "ASD", "mm/s²/√Hz")
        self.cursor = label("每 3 秒更新完整频谱", "small")
        fft_column.addWidget(self.cursor)
        self.fft.scene().sigMouseMoved.connect(self.read_cursor)
        self.fft.setXRange(0, 25600, padding=0)
        panel.addLayout(plots, 1)
        toggles = QHBoxLayout()
        self.checks = []
        for name in ("NMB 标尺", "FOC 屏蔽", "B(f)", "规则窗口"):
            check = QCheckBox(name)
            check.toggled.connect(self.redraw_frequency)
            self.checks.append(check)
            toggles.addWidget(check)
        toggles.addStretch()
        panel.addLayout(toggles)
        splitter.addWidget(left)
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        quant = self.tab("量化详情")
        self.rule_heading = label("V3.4 六维倍率   ·   NG ≥ 1.05×", "heading")
        quant.addWidget(self.rule_heading)
        self.bars = []
        for title in ("R1  奇次阶调制", "R2  中高频啸叫", "R3  高频谐振 A", "R4  高频谐振 B",
                      "R5  超声边带", "R6  多阶梳状谱"):
            row = QHBoxLayout()
            row.addWidget(label(title))
            progress = QProgressBar()
            progress.setRange(0, 150)
            progress.setFormat("—")
            row.addWidget(progress)
            quant.addLayout(row)
            self.bars.append(progress)
        self.details = label("等待频谱", "small")
        self.details.setWordWrap(True)
        quant.addWidget(self.details)
        self.z_status = label("NMB-1140 分型  ·  Z_O / Z_I / Z_B 待分型公式")
        self.z_status.setWordWrap(True)
        quant.addWidget(self.z_status)
        quant.addWidget(label("静态基线  ·  25,600 点合格包络已加载", "small"))
        quant.addStretch()
        focus = self.tab("实测回光")
        self.last_focus = label("等待实测 FM / FH", "value")
        focus.addWidget(self.last_focus)
        focus.addStretch()
        history = self.tab("历史报表")
        self.filter = QComboBox()
        self.filter.addItems(["全部", "OK", "NG", "RET"])
        self.filter.currentIndexChanged.connect(lambda: self.filter_changed.emit())
        filters = QHBoxLayout()
        filters.addWidget(self.filter)
        self.date_enabled = QCheckBox("日期")
        filters.addWidget(self.date_enabled)
        today = QDate.currentDate()
        self.first_day = QDateEdit(today.addDays(-7), calendarPopup=True)
        self.last_day = QDateEdit(today, calendarPopup=True)
        for edit in (self.first_day, self.last_day):
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setEnabled(False)
            edit.dateChanged.connect(lambda: self.filter_changed.emit())
            filters.addWidget(edit)
            self.date_enabled.toggled.connect(edit.setEnabled)
        self.date_enabled.toggled.connect(lambda: self.filter_changed.emit())
        history.addLayout(filters)
        self.records = table(("时间", "来源", "判定", "PLC 转速 (RPM)", "Sev"))
        history.addWidget(self.records)
        self.button(history, "导出当前结果 Excel", lambda: self.export_requested.emit())
        settings = self.tab("硬件标定")
        device = f"LabJack T7 · {daq['connection_type']} · {daq['identifier']} · {channel}"
        settings.addWidget(label(device))
        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems(["ACCELERATION", "VELOCITY_LDV"])
        self.mode.setCurrentText(calibration.signal_mode)
        form.addRow("输出类型", self.mode)
        self.sensitivity = self.number(form, "灵敏度  mV/g", calibration.sensitivity_mv_per_g)
        self.use_volts_sensitivity = QCheckBox("使用 V/(m/s²)")
        self.use_volts_sensitivity.setChecked(calibration.sensitivity_v_per_m_s2 is not None)
        form.addRow("加速度灵敏度单位", self.use_volts_sensitivity)
        self.volts_sensitivity = self.number(form, "灵敏度  V/(m/s²)",
                                             calibration.sensitivity_v_per_m_s2 or 1.0)
        self.speed_factor = self.number(form, "速度系数  (mm/s)/V", calibration.velocity_mm_s_per_v)
        self.gain = self.number(form, "标定增益 α", calibration.calibration_gain)
        self.window = QComboBox()
        self.window.addItems(["HANN", "RECTANGULAR"])
        self.window.setCurrentText(calibration.fft_window)
        form.addRow("FFT 窗", self.window)
        settings.addLayout(form)
        self.save_calibration_button = self.button(settings, "保存标定", self.submit)
        settings.addStretch()

    def tab(self, name):
        page = QWidget()
        self.tabs.addTab(page, name)
        return QVBoxLayout(page)

    @staticmethod
    def button(layout, title, callback):
        button = QPushButton(title)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    @staticmethod
    def number(form, name, value):
        box = QDoubleSpinBox()
        box.setDecimals(12)
        box.setRange(0.000001, 1e8)
        box.setValue(value)
        form.addRow(name, box)
        return box

    def submit(self):
        self.save_calibration.emit(dict(signal_mode=self.mode.currentText(),
                                       sensitivity_mv_per_g=self.sensitivity.value(),
                                       sensitivity_v_per_m_s2=(self.volts_sensitivity.value()
                                                               if self.use_volts_sensitivity.isChecked() else None),
                                       velocity_mm_s_per_v=self.speed_factor.value(),
                                       calibration_gain=self.gain.value(), fft_window=self.window.currentText()))

    def open_comparison(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入对比频谱", "", "CSV (*.csv)")
        if path:
            try:
                self.comparison = read_spectrum(path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "无法载入对比频谱", str(exc))
                return
            self.clear_reference.setEnabled(True)
            self.redraw_frequency()

    def clear_comparison(self):
        self.comparison = None
        self.clear_reference.setEnabled(False)
        self.redraw_frequency()

    @staticmethod
    def plot(layout, x, xu, y, yu):
        chart = pg.PlotWidget(background="#070b11")
        chart.setMinimumHeight(140)
        chart.setLabel("bottom", x, units=xu)
        chart.setLabel("left", y, units=yu)
        chart.showGrid(x=True, y=True, alpha=0.17)
        chart.setMenuEnabled(False)
        layout.addWidget(chart, 1)
        return chart

    def set_zoom(self):
        focused = self.zoom.isChecked()
        self.zoom.setText("全长 3 秒" if focused else "局部 25 ms")
        self.wave.setXRange(0, 0.025 if focused else 3, padding=0)
        self.wave.clear()
        archived = self.last[0].archived_waveform if self.last is not None else None
        if archived is not None:
            self.wave.setLabel("left", "振动", units=archived.unit)
            self.wave.plot(archived.time, archived.analysis, pen="#38bdf8")
            rms, vpp = (self.capture_metrics.get(key) for key in ("RMS", "Vpp"))
            stats = "历史时域 · 10 ms / 点"
            if rms is not None and vpp is not None:
                stats += f" · 实测 RMS {rms:.2f} {archived.unit} · 峰峰值 {vpp:.2f} {archived.unit}"
            self.stats.setText(stats)
            return
        if not self.last or self.last[0].voltage is None:
            self.stats.setText("当前记录无时域数据" if self.last else "等待采集")
            return
        capture = self.last[0]
        signal, unit = ac_signal(capture.voltage, capture.calibration)
        if focused:
            samples = min(signal.size, round(0.025 * SAMPLE_RATE))
            indexes = np.arange(samples)
        else:
            segments = signal.reshape(-1, 100)
            indexes = np.sort(np.stack((segments.argmin(axis=1), segments.argmax(axis=1)), axis=1), axis=1)
            indexes = (np.arange(len(segments))[:, None] * 100 + indexes).ravel()
        self.wave.setLabel("left", "振动", units=unit)
        self.wave.plot(indexes / SAMPLE_RATE, signal[indexes], pen="#38bdf8")
        self.stats.setText(f"3 秒 RMS {np.sqrt(np.mean(signal**2)):.2f} {unit}  ·  "
                           f"峰峰值 {np.ptp(signal):.2f} {unit}")

    def update_preview(self, preview):
        if self.zoom.isChecked():
            return
        self.wave.setLabel("left", "振动", units=preview.unit)
        self.wave.setXRange(0, 1.5, padding=0)
        self.wave.plot(preview.time, preview.values, clear=True, pen="#38bdf8")
        self.stats.setText(f"实时 RMS {preview.rms:.2f} {preview.unit}  ·  "
                           f"峰峰值 {preview.vpp:.2f} {preview.unit}")

    def update_capture(self, capture, result, *, saved_metrics=None):
        self.last = capture, result
        self.capture_metrics = {**(result.metrics() if result is not None else {}), **(saved_metrics or {})}
        self.zoom.setEnabled(capture.archived_waveform is None)
        if capture.archived_waveform is not None:
            self.zoom.setChecked(False)
        self.checks[2].setEnabled(result is not None)
        self.cursor.setText("历史频谱 · 1 Hz 单列 ASD" if capture.compact_spectrum else "每 3 秒更新完整频谱")
        self.set_zoom()
        self.reset_frequency_range = True
        self.redraw_frequency()
        values = self.capture_metrics
        threshold = values.get("production_ng_threshold", FROZEN_V34.sev_ng_threshold)
        self.rule_heading.setText(f"V3.4 六维倍率   ·   NG ≥ {threshold:g}×")
        for i, b in enumerate(self.bars, 1):
            score = values.get(f"R{i}")
            b.setMaximum(max(150, round(threshold * 100) + 20))
            b.setValue(min(b.maximum(), int(score*100)) if score is not None else 0)
            b.setFormat(f"{score:.3f}×" if score is not None else "—")
            color = "#f43f5e" if score is not None and score >= threshold else "#38bdf8"
            b.setStyleSheet(f"QProgressBar::chunk {{background:{color}}}")
        if "FU" in values:
            self.details.setText(f"FM {values['FM']:.2f}    FH {values['FH']:.2f}    FU {values['FU']:.2f}\n"
                                 f"A300 {values['A300']:.2f}    A600 {values['A600']:.2f}    1X {values['F1X']} Hz\n"
                                 f"U30G {values['U30G']:.3f}    14790sn {values['SN14790']:.3f}    W5_sn {values['W5_sn']:.3f}")
            self.last_focus.setText(f"FM {values['FM']:.2f}   ·   FH {values['FH']:.2f}")
        else:
            self.details.setText("无已保存判定指标")
            self.last_focus.setText("无已保存 FM / FH")

    def redraw_frequency(self):
        chart = self.fft
        chart.clear()
        if self.comparison is not None:
            chart.plot(self.comparison.asd_full, pen="#a78bfa")
        if self.last is None:
            return
        capture, result = self.last
        curve = chart.plot(capture.spectrum.asd_full, pen="#fbbf24")
        curve.setZValue(2)
        harm, mask, bg, rules = (cb.isChecked() for cb in self.checks)
        if bg and result is not None:
            chart.plot(result.background, pen="#38bdf8")
        f1x = self.capture_metrics.get("F1X")
        if harm and f1x is not None:
            for name, freq in markers(f1x).items():
                chart.addItem(pg.InfiniteLine(freq, pen="#397188", label=name))
        spans = set()
        if rules:
            spans.update((*COMB, *ODD, *ULTRA, *HIGH_A, *HIGH_B, (14770,14810)))
        for a,b in spans:
            region = pg.LinearRegionItem((a,b), movable=False, brush=(68,98,145,25), pen=None)
            region.setZValue(-5)
            chart.addItem(region)
        if mask:
            # Paint the complete mask in one plot item to keep zoom/pan responsive.
            edges = np.flatnonzero(np.diff(np.r_[False, EXCLUDED, False]))
            chart.addItem(pg.BarGraphItem(x0=edges[::2]-.5, x1=edges[1::2]-.5, height=float(capture.spectrum.asd_full.max()),
                                          brush=(239,68,68,38), pen=None))
        if self.reset_frequency_range:
            chart.setXRange(0, 25600, padding=0)
            self.reset_frequency_range = False

    def read_cursor(self, point):
        if self.last and self.fft.sceneBoundingRect().contains(point):
            hz = round(self.fft.plotItem.vb.mapSceneToView(point).x())
            full = self.last[0].spectrum.asd_full
            if 0 <= hz < len(full):
                start, stop = max(0, hz - 3), min(len(full), hz + 4)
                peak = start + int(full[start:stop].argmax())
                sn = ""
                result = self.last[1]
                if result is not None:
                    background = result.background[peak]
                    denom = max(background + 2, 3.5 if peak < 10000 else 6.5)
                    if np.isfinite(background):
                        sn = f"    SNR {(full[peak] + 2)/denom:.3f}"
                self.cursor.setText(f"{peak:,} Hz    ASD {full[peak]:.3f} mm/s²/√Hz{sn}")

    def history_dates(self):
        if not self.date_enabled.isChecked():
            return "", ""
        return (self.first_day.date().toString("yyyy-MM-dd"),
                self.last_day.date().addDays(1).toString("yyyy-MM-dd"))

    def refresh_history(self, rows):
        values = []
        for row in rows:
            metrics = json.loads(row["metrics"])
            severity = metrics.get("Sev_34")
            values.append((row["time"], row["source"], row["output"], metrics.get("PLC_RPM", "—"),
                           f"{severity:.3f}×" if severity is not None else "—"))
        fill_table(self.records, values)
