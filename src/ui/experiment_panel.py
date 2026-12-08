from dataclasses import replace

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                             QLabel, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from src.algo.v34_params import ExperimentProfile, LIMITS, SPECKLE_POLICIES, V34Params


class ExperimentPanel(QWidget):
    save_requested = pyqtSignal(object)
    activate_requested = pyqtSignal(object)
    reset_requested = pyqtSignal()
    unlock_requested = pyqtSignal()

    def __init__(self, profile):
        super().__init__()
        layout = QVBoxLayout(self)
        self.profile_label = QLabel(wordWrap=True)
        layout.addWidget(self.profile_label)
        self.unlock = QPushButton("解锁工艺设置")
        self.unlock.clicked.connect(self.unlock_requested.emit)
        layout.addWidget(self.unlock)
        self.editor = QScrollArea(widgetResizable=True)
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
        form.addRow("复测仍高散斑时的处置", self.policy)
        self.editor.setWidget(fields)
        layout.addWidget(self.editor, 1)
        self.actions = QWidget()
        actions = QVBoxLayout(self.actions)
        load = QPushButton("载入当前生产参数")
        load.clicked.connect(lambda: self.load_fields(replace(self.profile, params=self.profile.production_params)))
        save = QPushButton("保存旁路试验")
        save.clicked.connect(lambda: self.request_save(self.save_requested))
        activate = QPushButton("保存并生效")
        activate.setToolTip("门限和复测策略用于生产，去毛刺和包络开关用于旁路。")
        activate.clicked.connect(lambda: self.request_save(self.activate_requested))
        reset = QPushButton("一键恢复 V3.4 出厂冻结值")
        reset.clicked.connect(self.reset_requested.emit)
        for button in (load, save, activate, reset):
            actions.addWidget(button)
        layout.addWidget(self.actions)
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
        self.profile = profile
        self.load_fields(profile)
        current = profile.revision() if profile.enabled else "试验关闭"
        production = profile.production_params.revision()
        policy = SPECKLE_POLICIES[profile.production_params.speckle_retry_fail_policy]
        self.profile_label.setText(f"生产 · {production}\n复测仍高散斑 · {policy}\n旁路 · {current}")

    def set_access(self, *, idle, unlocked):
        self.unlock.setVisible(not unlocked)
        self.unlock.setEnabled(idle)
        self.editor.setEnabled(idle and unlocked)
        self.actions.setEnabled(idle and unlocked)

    def request_save(self, signal):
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
        signal.emit(profile)
