"""Small custom widgets shared by the app window and the setup wizard."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QFrame, QPushButton, QSizePolicy, QSlider, QWidget

from .styles import ACCENT, BG, BORDER, ELEV, FAINT, MUTED, TEXT


class BrandGlyph(QWidget):
    """The minimal Eidolon mark: an accent diamond with a core dot, drawn in code (no image files)."""

    def __init__(self, size: int = 20) -> None:
        super().__init__()
        self._size = size
        self.setFixedSize(size, size)
        self.setToolTip("Eidolon")

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        s = float(self._size)
        c = s / 2
        outer = QPolygonF([QPointF(c, 1.5), QPointF(s - 1.5, c), QPointF(c, s - 1.5), QPointF(1.5, c)])
        p.setPen(QPen(QColor(ACCENT), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(outer)
        inner = QPolygonF([QPointF(c, c - 3), QPointF(c + 3, c), QPointF(c, c + 3), QPointF(c - 3, c)])
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ACCENT))
        p.drawPolygon(inner)


class VramPill(QWidget):
    """Compact read-only VRAM indicator for the header: a mini usage bar and a GB readout.

    Fixed size, so live updates never shove the rest of the header sideways. Degrades to a subtle
    "VRAM: —" when ComfyUI cannot be reached or does not report its memory; the total is only shown
    when /system_stats actually carries it.
    """

    WIDTH = 150
    HEIGHT = 18

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(self.WIDTH, self.HEIGHT)
        self._used: Optional[float] = None
        self._total: Optional[float] = None
        self.setToolTip("Video memory in use could not be read.")

    def set_stats(self, used: Optional[float], total: Optional[float]) -> None:
        """Record the latest /system_stats reading; (None, None) is the degraded "VRAM: —" state."""
        self._used, self._total = used, total
        if used is None:
            self.setToolTip("Video memory in use could not be read from ComfyUI.")
        elif total:
            self.setToolTip(f"VRAM in use: {used:.1f} GB of {total:.0f} GB (ComfyUI)")
        else:
            self.setToolTip(f"VRAM in use: {used:.1f} GB (the card total is not reported)")
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = float(self.width()), float(self.height())
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(QColor(ELEV))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), (h - 1) / 2, (h - 1) / 2)
        font = QFont(self.font())
        font.setPointSizeF(7.5)
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        if self._used is None:
            p.setPen(QColor(FAINT))
            p.drawText(self.rect(), Qt.AlignCenter, "VRAM: \u2014")
            return
        frac = self._used / self._total if self._total and self._total > 0 else None
        if frac is not None:
            fill_w = max(0.0, min(1.0, frac)) * (w - 3)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(ACCENT))
            p.drawRoundedRect(QRectF(1.5, 1.5, fill_w, h - 3), (h - 3) / 2, (h - 3) / 2)
        text = f"VRAM {self._used:.1f} / {self._total:.0f} GB" if self._total else f"VRAM {self._used:.1f} GB"
        p.setPen(QColor(TEXT))
        p.drawText(self.rect(), Qt.AlignCenter, text)


class ResettableSlider(QSlider):
    """A slider whose double-click restores its documented default; dragging and single clicks are untouched."""

    def __init__(self, orientation: Qt.Orientation, default_value: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(orientation, parent)
        self._default = default_value

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.setValue(self._default)
        event.accept()


class ClickableCard(QFrame):
    """A framed card that emits ``clicked`` on a left press inside it (history filmstrip cards)."""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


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
