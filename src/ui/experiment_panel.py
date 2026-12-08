from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                             QLabel, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from src.algo.v34_params import ExperimentProfile, LIMITS, SPECKLE_POLICIES, V34Params


class ExperimentPanel(QWidget):
    save_requested = pyqtSignal(object)

    def __init__(self, profile):
        super().__init__()
        layout = QVBoxLayout(self)
        self.profile_label = QLabel(wordWrap=True)
        layout.addWidget(self.profile_label)
        scroll = QScrollArea(widgetResizable=True)
        fields = QWidget()
        form = QFormLayout(fields)
        self.active = QCheckBox("为本机测试记录计算旁路指标")
        self.despeckle = QCheckBox("时域去毛刺")
        self.envelope = QCheckBox("Hilbert 平方包络")
        form.addRow(self.active)
        form.addRow(self.despeckle, self.envelope)
        self.values = {}
        for key, (label, low, high) in LIMITS.items():
            control = self.number(low, high)
            self.values[key] = control
            form.addRow(label, control)
        self.rules = []
        for index in range(1, 7):
            enabled, scale = QCheckBox("启用"), self.number(0.5, 2.0)
            pair = QHBoxLayout()
            pair.addWidget(enabled)
            pair.addWidget(scale)
            form.addRow(f"R{index} 倍率", pair)
            self.rules.append((enabled, scale))
        self.policy = QComboBox()
        for key, label in SPECKLE_POLICIES.items():
            self.policy.addItem(label, key)
        form.addRow("复测仍高散斑时的试验建议", self.policy)
        scroll.setWidget(fields)
        layout.addWidget(scroll, 1)
        actions = QHBoxLayout()
        reset = QPushButton("载入 V3.4 默认值")
        reset.clicked.connect(lambda: self.load_fields(ExperimentProfile()))
        save = QPushButton("保存试验配置")
        save.clicked.connect(self.request_save)
        actions.addWidget(reset)
        actions.addWidget(save)
        layout.addLayout(actions)
        self.apply_profile(profile)

    @staticmethod
    def number(low, high):
        control = QDoubleSpinBox()
        control.setDecimals(3)
        control.setRange(low, high)
        control.setSingleStep(0.05)
        return control

    def load_fields(self, profile):
        self.active.setChecked(profile.enabled)
        self.despeckle.setChecked(profile.enable_despeckle)
        self.envelope.setChecked(profile.enable_envelope)
        for key, control in self.values.items():
            control.setValue(getattr(profile.params, key))
        for index, (enabled, scale) in enumerate(self.rules):
            enabled.setChecked(profile.params.rule_enabled[index])
            scale.setValue(profile.params.rule_scale[index])
        self.policy.setCurrentIndex(self.policy.findData(profile.params.speckle_retry_fail_policy))

    def apply_profile(self, profile):
        self.load_fields(profile)
        current = profile.revision() if profile.enabled else "试验关闭"
        self.profile_label.setText(f"当前生效 · {current} · 生产使用冻结 V3.4")

    def request_save(self):
        try:
            settings = V34Params(**{key: control.value() for key, control in self.values.items()},
                                 rule_enabled=tuple(enabled.isChecked() for enabled, _ in self.rules),
                                 rule_scale=tuple(scale.value() for _, scale in self.rules),
                                 speckle_retry_fail_policy=self.policy.currentData())
            profile = ExperimentProfile(self.active.isChecked(), self.despeckle.isChecked(),
                                        self.envelope.isChecked(), settings)
        except ValueError as exc:
            QMessageBox.warning(self, "试验参数无效", str(exc))
            return
        self.save_requested.emit(profile)
