from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from src.algo.v34_params import FROZEN_V34


class FocusDialog(QDialog):
    def __init__(self, parent, warn_fh):
        super().__init__(parent)
        self.warn_fh = warn_fh
        self.setWindowTitle("实时对焦")
        self.setMinimumWidth(365)
        layout = QVBoxLayout(self)
        self.location = QLabel("等待 PLC 托盘和点位")
        layout.addWidget(self.location)
        values = QHBoxLayout()
        self.fm = QLabel("FM  —", objectName="heading")
        self.fh = QLabel("FH  —", objectName="heading")
        values.addWidget(self.fm)
        values.addWidget(self.fh)
        layout.addLayout(values)
        self.status = QLabel("待机", wordWrap=True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.start = QPushButton("开始对焦")
        self.stop = QPushButton("停止对焦")
        self.stop.setEnabled(False)
        buttons.addWidget(self.start)
        buttons.addWidget(self.stop)
        layout.addLayout(buttons)

    def set_location(self, plc):
        self.location.setText(f"托盘 {plc.tray or '—'} · 点位 {plc.position or '—'}"
                              if plc else "PLC 暂无托盘点位")

    def set_status(self, message, color="#94a3b8"):
        self.status.setText(message)
        self.status.setStyleSheet(f"color: {color}; font-weight: 600")

    def set_running(self, running):
        self.start.setEnabled(not running)
        self.stop.setEnabled(running)
        if not running:
            self.fm.setText("FM  —")
            self.fh.setText("FH  —")

    def update_reading(self, fm, fh):
        self.fm.setText(f"FM  {fm:.2f}")
        self.fh.setText(f"FH  {fh:.2f}")
        params = FROZEN_V34
        if fm < params.fm_loss_hard or max(fm, fh) >= params.floor_saturation_max:
            message, color = "无回光或饱和", "#fb7185"
        elif fm < params.fm_loss_soft or fh >= params.fh_speckle_threshold:
            message, color = "弱回光或高散斑", "#fb923c"
        elif fh >= self.warn_fh:
            message, color = "FH 偏高", "#fbbf24"
        else:
            message, color = "回光平稳", "#34d399"
        self.set_status(f"● {message} · 3 秒滚动窗口", color)
