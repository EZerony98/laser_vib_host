from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from src.algo.fft_asd import SAMPLE_RATE, SAMPLES
from src.storage.diagnostic_waveforms import SHORT_SAMPLES


class DiagnosticDialog(QDialog):
    def __init__(self, parent, row, short_path, bundle):
        super().__init__(parent)
        self.setWindowTitle("诊断波形")
        self.resize(760, 420)
        line = f"{row['serial'] or '无SN'} · {row['time'].replace('T', ' ')}"
        self.bundle = bundle
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(line))
        self.note = QLabel("短波形尚未保存或已超出保留期限")
        layout.addWidget(self.note)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "采集时间", units="s")
        self.plot.setLabel("left", "原始电压", units="V")
        self.plot.showGrid(x=True, y=True, alpha=0.24)
        layout.addWidget(self.plot, 1)
        if short_path.is_file():
            try:
                self.show_short(short_path)
            except (OSError, ValueError, KeyError, BadZipFile):
                self.note.setText("短波形文件无法读取")
        if bundle is not None:
            actions = QHBoxLayout()
            layout.addLayout(actions)
            opening = QPushButton("打开完整样本")
            opening.clicked.connect(self.open_bundle)
            actions.addWidget(opening)
            save = QPushButton("另存完整样本")
            save.clicked.connect(self.copy_bundle)
            actions.addWidget(save)
            actions.addStretch()

    def show_short(self, path):
        with np.load(path, allow_pickle=False) as raw:
            voltage, start = raw["volts"], int(raw["start_sample"].item())
            if (voltage.shape != (SHORT_SAMPLES,) or not np.isfinite(voltage).all()
                    or not 0 <= start <= SAMPLES - SHORT_SAMPLES):
                raise ValueError("无效的短波形")
            reason = "针刺附近" if raw["selection"].item() == "spike" else "采集中段"
            attempt = raw["attempts"].item()
        time = (start + np.arange(SHORT_SAMPLES)) / SAMPLE_RATE
        self.plot.plot(time, voltage, pen="#38bdf8")
        self.note.setText(f"第 {attempt} 次采集 · {reason} · {time[0]:.3f} s 起 · 180 ms")

    def open_bundle(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.bundle.resolve()))):
            QMessageBox.warning(self, "完整样本", "样本目录不可用")

    def copy_bundle(self):
        dest = QFileDialog.getExistingDirectory(self, "选择典型样本备份目录")
        if not dest:
            return
        dest = Path(dest).resolve()
        if dest.is_relative_to(self.bundle.parent.parent.resolve()):
            QMessageBox.warning(self, "另存完整样本", "请选择滚动存档目录之外的备份目录")
            return
        target = dest / self.bundle.name
        try:
            if target.exists():
                raise FileExistsError(f"样本已存在 · {target}")
            with TemporaryDirectory(dir=dest) as staging:
                copy = Path(staging) / self.bundle.name
                shutil.copytree(self.bundle, copy)
                copy.rename(target)
        except OSError as exc:
            QMessageBox.warning(self, "另存完整样本失败", str(exc))
        else:
            self.note.setText(f"完整样本已另存到 {target}")
