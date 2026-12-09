import json

from PyQt6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from src.plc.decisions import CATEGORY_LABELS, recorded_category

COLORS = {"OK": "#34d399", "NG": "#fb7185", "RET": "#fbbf24", "WAIT": "#7dd3fc", "BUSY": "#7dd3fc"}


def label(text="", name=""):
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


def frame(name="panel"):
    widget = QFrame()
    widget.setObjectName(name)
    return widget


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().hide()
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    widget.horizontalHeader().setStretchLastSection(True)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setAlternatingRowColors(True)
    return widget


def fill_table(widget, rows):
    widget.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            widget.setItem(i, j, QTableWidgetItem(str(value)))


class ProductionView(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.banner = frame("verdict")
        line = QHBoxLayout(self.banner)
        line.setContentsMargins(10, 6, 10, 6)
        self.code = label()
        self.code.setMinimumWidth(64)
        line.addWidget(self.code)
        self.detail = label("等待设备连接")
        self.detail.setWordWrap(True)
        line.addWidget(self.detail, 3)
        self.metrics = label("", "small")
        line.addWidget(self.metrics)
        layout.addWidget(self.banner)
        toolbar = QHBoxLayout()
        self.record_count = label("记录 0", "heading")
        self.progress = label("", "small")
        toolbar.addWidget(self.record_count)
        toolbar.addWidget(self.progress)
        toolbar.addStretch()
        self.categories = label("", "small")
        toolbar.addWidget(self.categories)
        self.shift = label("", "small")
        toolbar.addWidget(self.shift)
        layout.addLayout(toolbar)
        self.log = table(("时间", "型号", "托盘", "点位", "产品 SN", "RMS", "峰峰值",
                          "1X", "PLC 转速 (RPM)", "Sev", "次数", "结果", "分类", "判定依据"))
        self.log.setMinimumHeight(96)
        layout.addWidget(self.log, 1)
        self.paint_verdict("WAIT")

    def paint_verdict(self, code, detail=""):
        color = COLORS[code]
        self.banner.setStyleSheet(f"QFrame#verdict {{background:#111c27;border:1px solid {color};border-radius:6px;}}")
        self.code.setStyleSheet(f"color:{color};font-size:22px;font-weight:800")
        self.code.setText({"RET": "重测", "WAIT": "待机", "BUSY": "采集"}.get(code, code))
        self.detail.setText(detail or "等待完整采集")
        self.metrics.clear()

    def show_result(self, outcome, detail):
        self.paint_verdict(outcome.output, detail)
        result = outcome.result
        readings = []
        if result is not None:
            readings.extend((f"Sev {result.severity:.3f}×", f"1X 推算 {result.f1x*60:,} RPM",
                             f"FM {result.fm:.2f} / FH {result.fh:.2f}"))
        if outcome.plc_rpm is not None:
            readings.append(f"PLC {outcome.plc_rpm:,} RPM")
        self.metrics.setText("   ·   ".join(readings))

    def refresh(self, records, stats):
        total, ok, ng, direct, ret, categories = stats
        self.record_count.setText(f"记录 {len(records)}")
        ratio = f"{100*direct/total:.1f}%" if total else "—"
        self.shift.setText(f"当班 {total}   OK {ok}   NG {ng}   重测 {ret}   一次直通率 {ratio}")
        self.categories.setText(f"当班超限 {categories['bearing_limit']} · 测量异常 {categories['measurement_error']}"
                                f" · 临界 {categories['borderline']}")
        self.categories.setToolTip(f"测量异常含高散斑放行 {categories['speckle_pass']} · 未分类 {categories['unknown']}")
        rows = []
        for row in records:
            metrics = json.loads(row["metrics"])
            rms, vpp = metrics.get("RMS"), metrics.get("Vpp")
            fields = (f"{rms:.2f}", f"{vpp:.2f}") if rms is not None else ("—", "—")
            shaft = metrics.get("F1X")
            plc_rpm = metrics.get("PLC_RPM")
            severity = metrics.get("Sev_34")
            rows.append((row["time"].replace("T", " "), row["model"], row["tray"], row["position"] or "",
                         row["serial"], *fields, f"{shaft} Hz" if shaft is not None else "—",
                         plc_rpm if plc_rpm is not None else "—", f"{severity:.3f}" if severity is not None else "—",
                         row["attempts"], row["output"], CATEGORY_LABELS[recorded_category(row["output"], metrics)],
                         row["detail"]))
        fill_table(self.log, rows)
        self.log.scrollToBottom()
