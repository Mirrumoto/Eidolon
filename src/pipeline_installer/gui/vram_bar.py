"""Bar graphic showing estimated peak video memory per card."""
from __future__ import annotations

from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..vram import CardEstimate
from .styles import ACCENT, ELEV, ERR, FAINT, TEXT, clear_layout, repolish

COLORS = {"other": FAINT, "image": ACCENT, "llm": "#9B8CF5", "free": ELEV}


class _Bar(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(12)
        self.est: CardEstimate | None = None

    def set_estimate(self, est: CardEstimate) -> None:
        self.est = est
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        if self.est is None:
            return
        e = self.est
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        scale = max(e.capacity_gb, e.total_gb)  # extend past the card when the estimate overflows
        w, h = self.width() - 1, self.height()
        cap_w = e.capacity_gb / scale * w
        track = QPainterPath()
        track.addRoundedRect(QRectF(0, 0, cap_w, h), h / 2, h / 2)
        p.fillPath(track, QColor(COLORS["free"]))

        p.setClipPath(track)
        x = 0.0
        for kind, gb in (("other", e.other_gb), ("image", e.image_gb), ("llm", e.llm_gb)):
            if gb <= 0:
                continue
            seg = gb / scale * w
            p.fillRect(QRectF(x, 0, seg, h), QColor(COLORS[kind]))
            x += seg
        p.setClipping(False)

        if e.status == "over" and w > cap_w:
            over = QPainterPath()
            over.addRoundedRect(QRectF(cap_w + 3, 0, w - cap_w - 3, h), h / 2, h / 2)
            p.fillPath(over, QColor(ERR))
        p.setPen(QPen(QColor(TEXT), 2))
        p.drawLine(int(cap_w), -2, int(cap_w), h + 2)


class VramPanel(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("dock")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(40, 14, 40, 14)
        self.lay.setSpacing(6)
        title = QLabel("Estimated video memory at peak")
        title.setObjectName("heading")
        self.lay.addWidget(title)

        legend = QHBoxLayout()
        for kind, text in (("other", "In use now (Windows, other programs)"), ("image", "Image and 3D pipeline"), ("llm", "Chat assistant")):
            sw = QLabel()
            sw.setFixedSize(10, 10)
            sw.setStyleSheet(f"background:{COLORS[kind]}; border-radius:5px;")
            legend.addWidget(sw)
            lab = QLabel(text)
            lab.setObjectName("caption")
            legend.addWidget(lab)
            legend.addSpacing(12)
        legend.addStretch(1)
        self.lay.addLayout(legend)

        self.rows = QVBoxLayout()
        self.lay.addLayout(self.rows)
        self.note = QLabel("")
        self.note.setObjectName("caption")
        self.note.setWordWrap(True)
        self.lay.addWidget(self.note)

    def _clear(self) -> None:
        clear_layout(self.rows)

    def show_estimates(self, cards: list[CardEstimate]) -> None:
        self._clear()
        stage = ""
        for est in cards:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 4, 0, 4)
            bl.setSpacing(3)
            head = QLabel(f"<b>{est.gpu.name}</b> ({est.capacity_gb:.0f} GB)")
            bar = _Bar()
            bar.set_estimate(est)
            parts = [f"{est.other_gb:.1f} GB in use now" + ("" if est.other_known else " (assumed)")]
            if est.image_gb:
                parts.append(f"{est.image_gb:.1f} GB pipeline")
            if est.llm_gb:
                parts.append(f"{est.llm_gb:.1f} GB assistant")
            detail = QLabel(" + ".join(parts) + f" = <b>{est.total_gb:.1f}</b> of {est.capacity_gb:.1f} GB")
            detail.setObjectName("muted")
            status = QLabel(self._status_text(est))
            status.setWordWrap(True)
            status.setObjectName({"ok": "good", "tight": "warn", "over": "warn"}[est.status])
            repolish(status)
            for w in (head, bar, detail, status):
                bl.addWidget(w)
            self.rows.addWidget(box)
            stage = stage or est.stage
        self.note.setText(
            "Estimates, not measurements. The image model loads and unloads in stages, so the pipeline figure is its heaviest stage"
            + (f" ({stage})" if stage else "")
            + ", not the sum of every file. Close other programs that use the graphics card for the most accurate picture."
        )

    @staticmethod
    def _status_text(est: CardEstimate) -> str:
        spare = est.spare_gb
        if est.status == "ok":
            return f"Fits, with about {spare:.1f} GB to spare."
        if est.status == "tight":
            return f"Fits, but only about {spare:.1f} GB to spare. Close other programs that use the graphics card."
        return (f"About {-spare:.1f} GB over. ComfyUI will move part of the models to system memory, which still works but is slower. "
                "Closing other programs that use the card helps.")
