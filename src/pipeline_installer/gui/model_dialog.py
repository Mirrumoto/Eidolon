"""Dialog for installing and switching the image model from inside the app."""
from __future__ import annotations

import html
import threading
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from ..config import InstallConfig
from ..downloader import Cancelled
from ..manifest import Manifest
from ..switcher import GIB, ModelOption, SwitchError, list_options, switch_model
from .styles import ERR, OK, clear_layout, repolish
from .widgets import make_disclosure

TITLE = "Image models"


class _SwitchWorker(QThread):
    progress = Signal(float, str)
    done = Signal()
    failed = Signal(str)

    def __init__(self, job: Callable[[Callable[[float, str], None]], None]):
        super().__init__()
        self.job = job

    def run(self) -> None:
        try:
            self.job(self.progress.emit)
            self.done.emit()
        except Cancelled:
            self.failed.emit("Cancelled.")
        except (SwitchError, OSError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Unexpected error: {exc}")


def _size_text(nbytes: int) -> str:
    return f"{nbytes / GIB:.1f} GB"


class ModelDialog(QDialog):
    switched = Signal()

    def __init__(self, cfg: InstallConfig, manifest: Manifest, total_gb: float, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.cfg, self.manifest, self.total_gb = cfg, manifest, total_gb
        self.cancel = threading.Event()
        self.worker: Optional[_SwitchWorker] = None
        self.buttons: dict[tuple[str, str], QPushButton] = {}
        self.cards: dict[tuple[str, str], QFrame] = {}
        self.setWindowTitle(TITLE)
        self.resize(640, 720)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(10)
        title = QLabel(TITLE)
        title.setObjectName("heading")
        card_text = f"{cfg.gpu.name}, {total_gb:.0f} GB of video memory" if total_gb > 0 else cfg.gpu.name
        intro = QLabel(f"Install another model and switch to it without leaving the app. Your card: {card_text}. "
                       "Models that need more video memory than your card has are greyed out.")
        intro.setObjectName("muted")
        intro.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(intro)

        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(0, 0, 6, 0)
        self.rows.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.body)
        root.addWidget(scroll, 1)

        self.progress_box = QFrame()
        self.progress_box.setObjectName("card")
        pl = QVBoxLayout(self.progress_box)
        pl.setContentsMargins(16, 12, 16, 12)
        pl.setSpacing(6)
        self.stage_label = QLabel("")
        self.stage_label.setObjectName("heading")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("muted")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel)
        for w in (self.stage_label, self.bar, self.detail_label):
            pl.addWidget(w)
        pl.addWidget(self.cancel_btn, 0, Qt.AlignRight)
        self.progress_box.setVisible(False)
        root.addWidget(self.progress_box)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.RichText)
        root.addWidget(self.message)

        adv = QWidget()
        al = QVBoxLayout(adv)
        al.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Hugging Face access token (only needed if a download is refused):")
        hint.setObjectName("muted")
        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.Password)
        al.addWidget(hint)
        al.addWidget(self.token_edit)
        root.addWidget(make_disclosure("Advanced", adv))
        root.addWidget(adv)

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        foot.addWidget(self.close_btn)
        root.addLayout(foot)

        self._rebuild()

    # -- rows -----------------------------------------------------------------
    def _rebuild(self) -> None:
        clear_layout(self.rows)
        self.buttons.clear()
        self.cards.clear()
        current_model = None
        for opt in list_options(self.cfg, self.manifest, self.total_gb):
            if opt.model_id != current_model:
                current_model = opt.model_id
                self._add_model_header(opt)
            self._add_variant(opt)
        self.rows.addStretch(1)

    def _add_model_header(self, opt: ModelOption) -> None:
        name = QLabel(opt.model_title)
        name.setObjectName("heading")
        name.setEnabled(opt.fit.enabled)
        tagline = QLabel(opt.tagline)
        tagline.setObjectName("muted")
        tagline.setWordWrap(True)
        tagline.setEnabled(opt.fit.enabled)
        self.rows.addSpacing(8)
        self.rows.addWidget(name)
        self.rows.addWidget(tagline)
        if opt.fit.note:
            note = QLabel(opt.fit.note)
            note.setObjectName("warn" if opt.fit.enabled else "bad")
            note.setWordWrap(True)
            self.rows.addWidget(note)

    def _add_variant(self, opt: ModelOption) -> None:
        key = (opt.model_id, opt.variant_key)
        card = QFrame()
        card.setObjectName("card")
        card.setProperty("selected", opt.active)
        card.setProperty("disabled_card", not opt.fit.enabled)
        card.setToolTip(opt.fit.note)
        row = QHBoxLayout(card)
        row.setContentsMargins(16, 12, 16, 12)
        text = QVBoxLayout()
        text.setSpacing(2)
        label = QLabel(opt.label)
        label.setWordWrap(True)
        status = QLabel("Installed" if opt.installed else f"Not installed. Download: {_size_text(opt.download_bytes)}")
        status.setObjectName("muted")
        text.addWidget(label)
        text.addWidget(status)
        if opt.active:
            btn = QPushButton("In use")
        elif opt.installed:
            btn = QPushButton("Use")
        else:
            btn = QPushButton("Install and use")
        btn.setEnabled(opt.fit.enabled and not opt.active)
        btn.clicked.connect(lambda _=False, o=opt: self._choose(o))
        row.addLayout(text, 1)
        row.addWidget(btn)
        label.setEnabled(opt.fit.enabled)
        status.setEnabled(opt.fit.enabled)
        self.rows.addWidget(card)
        self.buttons[key] = btn
        self.cards[key] = card
        repolish(card)

    # -- actions --------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.worker is not None

    def _licenses_text(self, model_id: str) -> str:
        lines = [f"- {lic['title']}: {lic['summary']}" for lic in self.manifest.licenses if model_id in lic.get("applies_to", [])]
        return "\n\nLicense terms for this model:\n" + "\n".join(lines) if lines else ""

    def _choose(self, opt: ModelOption) -> None:
        if self.busy or not opt.fit.enabled or opt.active:
            return
        if not opt.installed:
            ask = (f"Download {_size_text(opt.download_bytes)} for {opt.model_title}: {opt.label}, then switch to it?"
                   + self._licenses_text(opt.model_id))
            if QMessageBox.question(self, TITLE, ask) != QMessageBox.Yes:
                return
        self.cancel.clear()
        token = self.token_edit.text().strip()
        cfg, manifest, total = self.cfg, self.manifest, self.total_gb

        def job(report: Callable[[float, str], None]) -> None:
            switch_model(cfg, manifest, opt.model_id, opt.variant_key, total, token, report, self.cancel)

        self.stage_label.setText(f"Installing {opt.label}" if not opt.installed else f"Switching to {opt.label}")
        self.detail_label.setText("")
        self.bar.setRange(0, 0 if opt.installed else 1000)
        self.bar.setValue(0)
        self.message.setText("")
        self._set_busy(True)
        self.cancel_btn.setVisible(not opt.installed)
        self.worker = _SwitchWorker(job)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._worker_finished)
        self.worker.start()

    def _set_busy(self, on: bool) -> None:
        self.body.setEnabled(not on)
        self.progress_box.setVisible(on)
        self.close_btn.setEnabled(not on)
        self.cancel_btn.setEnabled(True)

    def _cancel(self) -> None:
        self.cancel.set()
        self.cancel_btn.setEnabled(False)

    def _on_progress(self, fraction: float, detail: str) -> None:
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(fraction * 1000))
        self.detail_label.setText(detail)

    def _on_done(self) -> None:
        label = self.manifest.image_models[self.cfg.image_model]["variants"][self.cfg.variant]["label"]
        self.message.setText(f"<span style='color:{OK}'><b>Done.</b></span> Now using {html.escape(label)}.")
        self.switched.emit()

    def _on_failed(self, msg: str) -> None:
        self.message.setText(f"<span style='color:{ERR}'><b>Could not switch:</b></span> {html.escape(msg)}")

    def _worker_finished(self) -> None:
        self.worker = None
        self._set_busy(False)
        self._rebuild()

    def reject(self) -> None:
        if not self.busy:
            super().reject()
