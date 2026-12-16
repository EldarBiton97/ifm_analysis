"""Shared controls. Scientific values retain the precision of typed text."""

from decimal import Decimal, InvalidOperation
import math
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QTableWidget,
    QTableWidgetItem,
    QAbstractItemView,
)


def button(title, callback):
    b = QPushButton(title)
    b.clicked.connect(lambda checked=False: callback())
    return b


def check(title, on=False, callback=None):
    c = QCheckBox(title)
    c.setChecked(on)
    if callback:
        c.toggled.connect(callback)
    return c


def combo(options, current=None):
    box = QComboBox()
    box.addItems(list(options))
    if current is not None:
        box.setCurrentText(current)
    return box


def note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


def save_path(parent, name, filters):
    path, chosen = QFileDialog.getSaveFileName(parent, "Export", name, filters)
    if not path:
        return ""
    suffix = chosen.split("*.")[-1].split(")")[0]
    if path.lower().endswith("." + suffix):
        return path
    from pathlib import Path
    from PyQt6.QtWidgets import QMessageBox

    final = path + "." + suffix
    if (
        Path(final).exists()
        and QMessageBox.question(parent, "Replace file?", f"Replace {final}?")
        != QMessageBox.StandardButton.Yes
    ):
        return ""
    return final


class Number(QAbstractSpinBox):
    textChanged = pyqtSignal(str)
    textEdited = pyqtSignal(str)
    returnPressed = pyqtSignal()
    stepped = pyqtSignal(str)

    def __init__(
        self,
        label,
        value,
        low,
        high,
        integer=False,
        changed=None,
        step=None,
        allow_blank=False,
        seed=None,
    ):
        super().__init__()
        self.label, self.low, self.high, self.integer = label, low, high, integer
        self._step = step
        self.allow_blank = allow_blank
        self._seed = seed
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.setCorrectionMode(QAbstractSpinBox.CorrectionMode.CorrectToPreviousValue)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setKeyboardTracking(True)
        self.lineEdit().setText("" if value is None else str(value))
        self.setToolTip(f"{label} · {low:g} to {high:g}" + (" · integer" if integer else ""))
        self.setMinimumWidth(84)
        self.lineEdit().textChanged.connect(self.textChanged.emit)
        self.lineEdit().textEdited.connect(self.textEdited.emit)
        self.lineEdit().returnPressed.connect(self.returnPressed.emit)
        if changed:
            self.textChanged.connect(lambda _: changed())

    def setText(self, text):
        self.lineEdit().setText("" if text is None else str(text))

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def _current_float(self):
        raw = self.lineEdit().text().strip()
        if not raw:
            return None
        try:
            v = float(raw)
        except ValueError:
            return None
        return v if math.isfinite(v) else None

    def _effective_step(self, current, direction=1):
        if callable(self._step):
            return self._step(current, direction)
        if self._step is not None:
            return self._step
        if self.integer:
            return 1
        span = self.high - self.low
        if span <= 2.5:
            return 0.01
        if current is None:
            return 0.5 if span <= 50 else 1.0
        mag = abs(current)
        if mag == 0:
            return 0.1 if span <= 10 else 1.0
        exp = math.floor(math.log10(mag))
        step = 10 ** (exp - 1)
        return min(step, 10.0) if span > 100 else min(step, 1.0)

    def _format_stepped(self, dec_val):
        if self.integer:
            return str(int(round(float(dec_val))))
        val = float(dec_val)
        if val == 0.0:
            val = 0.0
        return format(val, ".12g")

    def stepEnabled(self):
        v = self._current_float()
        if v is None:
            return (
                QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
                | QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
            )
        flags = QAbstractSpinBox.StepEnabledFlag.StepNone
        if v < self.high:
            flags |= QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
        if v > self.low:
            flags |= QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        return flags

    def stepBy(self, steps):
        if steps == 0:
            return
        direction = 1 if steps > 0 else -1
        raw = self.lineEdit().text().strip()
        step_size = None
        if not raw:
            base = 0.0
            if callable(self._seed):
                seeded = self._seed()
                if isinstance(seeded, tuple):
                    base, step_size = seeded
                elif seeded is not None:
                    base = seeded
            base = max(self.low, min(self.high, float(base)))
            if step_size is None:
                step_size = self._effective_step(base, direction)
            current_dec = Decimal(str(base))
        else:
            try:
                current_dec = Decimal(raw)
                current_f = float(current_dec)
                if not math.isfinite(current_f):
                    raise InvalidOperation
            except (InvalidOperation, ValueError):
                current_f = max(self.low, min(self.high, 0.0))
                current_dec = Decimal(str(current_f))
            step_size = self._effective_step(current_f, direction)

        step_dec = Decimal(str(step_size))
        new_dec = current_dec + step_dec * steps
        new_f = float(new_dec)
        if new_f < self.low:
            new_dec = Decimal(str(self.low))
        elif new_f > self.high:
            new_dec = Decimal(str(self.high))

        text = self._format_stepped(new_dec)
        self.lineEdit().setText(text)
        self.textEdited.emit(text)
        self.stepped.emit(text)

    def value(self):
        raw = self.lineEdit().text().strip()
        if not raw and self.allow_blank:
            return None
        try:
            v = float(raw)
        except ValueError as e:
            raise ValueError(f"{self.label} needs a number.") from e
        if not math.isfinite(v) or not self.low <= v <= self.high or self.integer and int(v) != v:
            raise ValueError(f"Check {self.toolTip()}.")
        return int(v) if self.integer else v


def fields(layout, title, specs, changed=None):
    group = QGroupBox(title)
    form = QFormLayout(group)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    values = []
    for spec in specs:
        widget = Number(*spec, changed=changed)
        form.addRow(spec[0], widget)
        values.append(widget)
    layout.addWidget(group)
    return values


class Sidebar(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setMinimumWidth(210)
        self.setWidget(QWidget())
        self.body = QVBoxLayout(self.widget())
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop)


class Report(QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.setMinimumHeight(155)


class ResultTable(QTableWidget):
    def __init__(self, labels):
        super().__init__(0, len(labels))
        self.setHorizontalHeaderLabels(labels)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.verticalHeader().hide()

    def populate(self, rows):
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(r, c, item)
        self.resizeColumnsToContents()
