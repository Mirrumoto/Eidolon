"""Small custom widgets shared by the app window and the setup wizard."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

from .styles import ACCENT, BG, BORDER, FAINT, MUTED, TEXT


def make_disclosure(text: str, target: QWidget, checked: bool = False) -> QPushButton:
    """A quiet toggle that shows or hides `target`."""
    btn = QPushButton()
    btn.setObjectName("disclosure")
    btn.setCheckable(True)
    btn.setCursor(Qt.PointingHandCursor)

    def sync(on: bool) -> None:
        target.setVisible(on)
        btn.setText(f"{'▾' if on else '▸'}  {text}")

    btn.toggled.connect(sync)
    btn.setChecked(checked)
    sync(checked)
    return btn


class ImageView(QWidget):
    """Shows one picture scaled to fit, or an empty-state message."""

    clicked = Signal()

    def __init__(self, title: str, hint: str) -> None:
        super().__init__()
        self._title, self._hint = title, hint
        self._pix: Optional[QPixmap] = None
        self._scaled: Optional[QPixmap] = None
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def has_image(self) -> bool:
        return self._pix is not None

    def set_image(self, pix: Optional[QPixmap]) -> None:
        self._pix = pix if pix is not None and not pix.isNull() else None
        self._scaled = None
        self.setCursor(Qt.PointingHandCursor if self._pix else Qt.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._pix is not None and event.button() == Qt.LeftButton:
            self.clicked.emit()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        area = self.rect().adjusted(8, 8, -8, -8)
        if self._pix is not None:
            if self._scaled is None or self._scaled.size() != self._fit(area.size()):
                self._scaled = self._pix.scaled(area.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = area.x() + (area.width() - self._scaled.width()) // 2
            y = area.y() + (area.height() - self._scaled.height()) // 2
            p.drawPixmap(x, y, self._scaled)
            return
        cx, cy = area.center().x(), area.center().y()
        p.setPen(QPen(QColor(FAINT), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(cx - 22, cy - 62, 44, 44), 10, 10)
        p.drawEllipse(QPointF(cx, cy - 47), 6, 6)
        p.drawArc(QRectF(cx - 12, cy - 38, 24, 16), 0, 180 * 16)
        title_font = QFont(self.font())
        title_font.setPointSizeF(11)
        title_font.setWeight(QFont.DemiBold)
        p.setFont(title_font)
        p.setPen(QColor(TEXT))
        p.drawText(QRectF(area.x(), cy - 4, area.width(), 26), Qt.AlignHCenter | Qt.AlignVCenter, self._title)
        hint_font = QFont(self.font())
        hint_font.setPointSizeF(9.5)
        p.setFont(hint_font)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(area.x() + 40, cy + 24, area.width() - 80, 60), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self._hint)

    def _fit(self, size: QSize) -> QSize:
        return self._pix.size().scaled(size, Qt.KeepAspectRatio)


class Stepper(QWidget):
    """Vertical list of wizard steps: done, current, upcoming."""

    ROW = 38

    def __init__(self, names: list[str]) -> None:
        super().__init__()
        self.names = names
        self.index = 0
        self.setMinimumHeight(self.ROW * len(names))
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(200, self.ROW * len(self.names))

    def set_index(self, i: int) -> None:
        self.index = i
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r, cx = 10, 14
        for i, name in enumerate(self.names):
            cy = i * self.ROW + self.ROW / 2
            done, current = i < self.index, i == self.index
            if i < len(self.names) - 1:
                p.setPen(QPen(QColor(ACCENT if done else BORDER), 1.5))
                p.drawLine(QPointF(cx, cy + r + 2), QPointF(cx, cy + self.ROW - r - 2))
            if done:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(110, 231, 249, 46))
                p.drawEllipse(QPointF(cx, cy), r, r)
                p.setPen(QPen(QColor(ACCENT), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline([QPointF(cx - 4, cy), QPointF(cx - 1, cy + 3), QPointF(cx + 4, cy - 3)])
            elif current:
                p.setPen(QPen(QColor(ACCENT), 1.8))
                p.setBrush(QColor(110, 231, 249, 46))
                p.drawEllipse(QPointF(cx, cy), r, r)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(ACCENT))
                p.drawEllipse(QPointF(cx, cy), 3.5, 3.5)
            else:
                p.setPen(QPen(QColor(BORDER), 1.5))
                p.setBrush(QColor(BG))
                p.drawEllipse(QPointF(cx, cy), r, r)
            font = QFont(self.font())
            font.setPointSizeF(10)
            font.setWeight(QFont.DemiBold if current else QFont.Normal)
            p.setFont(font)
            p.setPen(QColor(TEXT if current else MUTED if done else FAINT))
            p.drawText(QRectF(cx + r + 14, cy - 12, self.width() - cx - r - 14, 24), Qt.AlignLeft | Qt.AlignVCenter, name)
