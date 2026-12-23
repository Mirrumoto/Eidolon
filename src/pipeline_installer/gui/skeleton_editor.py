"""Interactive front | side | back OpenPose canvas: drag the handles to reshape the skeleton."""
from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..runtime.skeleton import HEAD_TOP, VIEW_JOINTS, VIEWS, Skeleton, label, load_generator
from .styles import ACCENT, BORDER, MUTED

ASPECT = 3 / 2  # three 512x1024 panels
HIT_RADIUS = 12.0
BASE_WIDTH = 1536.0  # the width at which the exported line widths are defined


class SkeletonEditor(QWidget):
    changed = Signal()
    hovered = Signal(str)  # "L_Shoulder  ·  Front view", or "" when the pointer is over nothing
    values = Signal(str)  # the active joint's numbers, refreshed on every drag step, or "" when there is none

    def __init__(self, skeleton: Skeleton) -> None:
        super().__init__()
        self.skeleton = skeleton
        self.symmetry = True
        self.export_size = (1536, 1024)  # the PNG size the pixel readout refers to
        self._hover: Optional[tuple[str, str]] = None  # (view, joint)
        self._drag: Optional[tuple[str, str]] = None
        self.setMouseTracking(True)
        self.setMinimumSize(360, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_skeleton(self, skeleton: Skeleton) -> None:
        self.skeleton = skeleton
        self._hover = self._drag = None
        self.update()

    # -- geometry ------------------------------------------------------------------------------
    def canvas_rect(self) -> QRectF:
        area = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        w = min(area.width(), area.height() * ASPECT)
        h = w / ASPECT
        return QRectF(area.center().x() - w / 2, area.center().y() - h / 2, w, h)

    def to_widget(self, view: str, nx: float, ny: float) -> QPointF:
        r = self.canvas_rect()
        pw = r.width() / 3
        return QPointF(r.x() + (VIEWS.index(view) + nx) * pw, r.y() + ny * r.height())

    def from_widget(self, view: str, pos: QPointF) -> tuple[float, float]:
        r = self.canvas_rect()
        pw = r.width() / 3
        return (pos.x() - r.x()) / pw - VIEWS.index(view), (pos.y() - r.y()) / r.height()

    def joint_at(self, pos: QPointF) -> Optional[tuple[str, str]]:
        best, best_d = None, HIT_RADIUS
        for view in VIEWS:
            for name, (nx, ny) in self.skeleton.view_points(view).items():
                p = self.to_widget(view, nx, ny)
                d = math.hypot(p.x() - pos.x(), p.y() - pos.y())
                if d <= best_d:
                    best, best_d = (view, name), d
        return best

    def describe(self, view: str, name: str) -> str:
        """Stored x / y / z of a joint plus where it lands in the exported strip (x is the front panel's, mirrored in the back)."""
        nx, ny = self.skeleton.view_points(view)[name]
        x, y, z = self.skeleton.points[name]
        w, h = self.export_size
        return (f"{label(name)}  \u00b7  {view.capitalize()}     x {x:.3f}    y {y:.3f}    z {z:.3f}     "
                f"\u2192  {(VIEWS.index(view) + nx) * w / 3:.0f}, {ny * h:.0f} px")

    # -- interaction (the Qt handlers below are thin wrappers so tests can drive these directly) --
    def press_at(self, pos: QPointF) -> bool:
        hit = self.joint_at(pos)
        self._drag = hit
        self._set_hover(hit)
        if hit:
            self.setCursor(Qt.ClosedHandCursor)
        return hit is not None

    def drag_to(self, pos: QPointF) -> None:
        if self._drag is None:
            return
        view, name = self._drag
        nx, ny = self.from_widget(view, pos)
        self.skeleton.move(name, view, nx, ny, self.symmetry)
        self.values.emit(self.describe(view, name))
        self.update()
        self.changed.emit()

    def release(self) -> None:
        self._drag = None
        self.unsetCursor()
        self.update()

    def hover_at(self, pos: QPointF) -> None:
        hit = self.joint_at(pos)
        self._set_hover(hit)
        self.setCursor(Qt.OpenHandCursor if hit else Qt.ArrowCursor)

    def _set_hover(self, hit: Optional[tuple[str, str]]) -> None:
        if hit == self._hover:
            return
        self._hover = hit
        text = f"{label(hit[1])}  \u00b7  {hit[0].capitalize()} view" if hit else ""
        self.setToolTip(text)
        self.hovered.emit(text)
        self.values.emit(self.describe(*hit) if hit else "")
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.LeftButton:
            self.press_at(event.position())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._drag is not None:
            self.drag_to(event.position())
        else:
            self.hover_at(event.position())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.LeftButton:
            self.release()
            self.hover_at(event.position())

    def leaveEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        if self._drag is None:
            self._set_hover(None)

    # -- painting ------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        gen = load_generator()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.canvas_rect()
        scale = r.width() / BASE_WIDTH
        pw = r.width() / 3
        p.fillRect(r, QColor(0, 0, 0))

        label_font = QFont(self.font())
        label_font.setPointSizeF(8)
        p.setFont(label_font)
        for i, view in enumerate(VIEWS):
            x = r.x() + i * pw
            if i:
                p.setPen(QPen(QColor(BORDER), 1))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x, r.bottom() - 20, pw, 16), Qt.AlignHCenter | Qt.AlignVCenter, view.upper())  # below the ground line, clear of the head
            gy = r.y() + self.skeleton.ground * r.height()
            p.setPen(QPen(QColor(64, 64, 64), 1))
            p.drawLine(QPointF(x + 8 * scale, gy), QPointF(x + pw - 8 * scale, gy))

        for view in VIEWS:
            pts = {n: self.to_widget(view, *xy) for n, xy in self.skeleton.view_points(view).items()}
            pen = QPen(Qt.white, max(2.0, 11 * scale))
            pen.setCapStyle(Qt.RoundCap)
            for joint_a, joint_b, color_key in gen.LIMBS:
                if joint_a in pts and joint_b in pts:
                    pen.setColor(QColor(*gen.COLORS[color_key]))
                    p.setPen(pen)
                    p.drawLine(pts[joint_a], pts[joint_b])
            radius = max(4.5, 7 * scale + 1.5)
            for name in VIEW_JOINTS[view]:
                state = "drag" if self._drag == (view, name) else "hover" if self._hover == (view, name) else ""
                self._draw_handle(p, pts[name], radius, name == HEAD_TOP, state)
        p.end()

    @staticmethod
    def _draw_handle(p: QPainter, c: QPointF, radius: float, hollow: bool, state: str) -> None:
        if hollow:  # the head-top marker only sizes the head crop, so it looks different from a joint
            p.setPen(QPen(QColor(ACCENT if state else MUTED), 1.5))
            p.setBrush(Qt.NoBrush)
            r = radius + 1
            p.drawPolygon(QPolygonF([QPointF(c.x(), c.y() - r), QPointF(c.x() + r, c.y()),
                                     QPointF(c.x(), c.y() + r), QPointF(c.x() - r, c.y())]))
            return
        if state:
            p.setPen(QPen(QColor(ACCENT), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, radius + 4, radius + 4)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ACCENT) if state == "drag" else QColor(255, 255, 255))
        p.drawEllipse(c, radius, radius)
