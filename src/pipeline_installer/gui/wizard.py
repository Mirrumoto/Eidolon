"""The installer wizard (PySide6)."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QScrollArea,
    QStackedWidget, QSizePolicy, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import __version__
from ..compat import default_gpu, evaluate_gpu, llm_availability, model_availability
from ..downloader import Cancelled
from ..engine import InstallEngine, InstallError, InstallResult
from ..hardware import HardwareReport, detect_hardware, disk_free_gb, simulated_report
from ..manifest import Manifest
from ..plan import Selection, build_plan
from ..vram import estimate_cards
from .styles import MUTED, OK, TEXT, WARN, apply_theme, apply_window_chrome, clear_layout, repolish
from .vram_bar import VramPanel
from .widgets import Stepper, make_disclosure

APP_TITLE = "Eidolon Setup"


class WizardState:
    def __init__(self, manifest: Manifest, simulate: Optional[str]):
        self.manifest = manifest
        self.simulate = simulate
        self.dry_run = simulate is not None
        self.report: Optional[HardwareReport] = None
        self.sel = Selection(image_model="")
        self.result: Optional[InstallResult] = None
        self.error: Optional[str] = None
        self.log: list[str] = []
        self.cancelled = False


def label(text: str = "", name: str = "", wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    lab.setTextFormat(Qt.RichText)
    if name:
        lab.setObjectName(name)
    return lab


class Card(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("card")
        self.setProperty("selected", False)
        self.setProperty("disabled_card", False)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(16, 14, 16, 14)
        self.layout_.setSpacing(6)
        self._radio: Optional[QRadioButton] = None

    def bind(self, radio: QRadioButton) -> None:
        """Make the whole card a click target for `radio`."""
        self._radio = radio
        self.setProperty("clickable", True)
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._radio is not None and self._radio.isEnabled() and event.button() == Qt.LeftButton:
            self._radio.setChecked(True)
        super().mouseReleaseEvent(event)

    def set_selected(self, on: bool) -> None:
        self.setProperty("selected", on)
        repolish(self)

    def set_disabled_look(self, on: bool) -> None:
        self.setProperty("disabled_card", on)
        if self._radio is not None:
            self.setCursor(Qt.ArrowCursor if on else Qt.PointingHandCursor)
        repolish(self)


class Page(QWidget):
    title = ""
    subtitle = ""
    short = ""
    next_text = "Next"
    changed = Signal()

    def __init__(self, state: WizardState):
        super().__init__()
        self.setObjectName("page")
        self.state = state

    def on_enter(self) -> None:
        pass

    def can_advance(self) -> bool:
        return True


# ---------------------------------------------------------------------------
class WelcomePage(Page):
    title = "Welcome to Eidolon"
    subtitle = "Turn a text description into a 3D character model, all on your own computer."
    short = "Welcome"

    STEPS = (
        ("Check your computer", "Looks at your graphics card(s) and checks they have enough video memory."),
        ("Choose your options", "Pick the image style and whether to add a chat assistant."),
        ("Install", "Downloads and installs everything it needs, then creates a shortcut."),
    )

    def __init__(self, state: WizardState):
        super().__init__(state)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 16, 40, 20)
        lay.setSpacing(14)
        for n, (head, text) in enumerate(self.STEPS, 1):
            card = Card()
            row = QHBoxLayout()
            row.setSpacing(14)
            badge = QLabel(str(n))
            badge.setObjectName("badge")
            badge.setFixedSize(28, 28)
            badge.setAlignment(Qt.AlignCenter)
            col = QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(label(head, "heading"))
            col.addWidget(label(text, "muted"))
            row.addWidget(badge, 0, Qt.AlignTop)
            row.addLayout(col, 1)
            card.layout_.addLayout(row)
            lay.addWidget(card)
        lay.addSpacing(6)
        lay.addWidget(label(
            "You do not need to install anything else first. The download is large (tens of gigabytes), so a fast "
            "connection and some patience help. If it is interrupted, run setup again and it will resume.", "muted"))
        lay.addWidget(label(
            "<b>Requirements:</b> Windows 10 or 11, an NVIDIA card (RTX 20-series or newer) or an AMD Radeon RX 7000 series card, "
            "with at least 12 GB of video memory.", "muted"))
        if state.simulate:
            lay.addWidget(label(f"<b>Simulation mode:</b> pretending to have the hardware profile '{state.simulate}'. "
                                "Nothing will be downloaded or installed.", "warn"))
        lay.addStretch(1)


# ---------------------------------------------------------------------------
class _ScanWorker(QThread):
    done = Signal(object)

    def __init__(self, manifest: Manifest, simulate: Optional[str]):
        super().__init__()
        self.manifest, self.simulate = manifest, simulate

    def run(self) -> None:
        if self.simulate:
            time.sleep(0.6)
            self.done.emit(simulated_report(self.simulate))
        else:
            self.done.emit(detect_hardware(self.manifest.data["amd_name_to_gfx"]))


class ScanPage(Page):
    title = "Your computer"
    subtitle = "Here is what we found. Choose the graphics card to use."
    short = "Hardware"

    def __init__(self, state: WizardState):
        super().__init__(state)
        self.worker: Optional[_ScanWorker] = None
        self.ok = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 16, 40, 10)
        lay.setSpacing(10)
        self.summary = label("", "muted")
        lay.addWidget(self.summary)
        self.cards = QVBoxLayout()
        self.cards.setSpacing(10)
        lay.addLayout(self.cards)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        row = QHBoxLayout()
        self.rescan = QPushButton("Scan again")
        self.rescan.clicked.connect(self.start_scan)
        row.addWidget(self.rescan)
        row.addStretch(1)
        lay.addLayout(row)
        self.verdict = label("", "")
        lay.addWidget(self.verdict)
        lay.addStretch(1)

    def on_enter(self) -> None:
        if self.state.report is None:
            self.start_scan()

    def start_scan(self) -> None:
        self.ok = False
        self.changed.emit()
        self.rescan.setEnabled(False)
        self.summary.setText("Scanning your hardware...")
        self._clear()
        self.worker = _ScanWorker(self.state.manifest, self.state.simulate)
        self.worker.done.connect(self._finished)
        self.worker.start()

    def _clear(self) -> None:
        for b in self.group.buttons():
            self.group.removeButton(b)
        clear_layout(self.cards)

    def _finished(self, report: HardwareReport) -> None:
        self.state.report = report
        self.rescan.setEnabled(True)
        m = self.state.manifest
        n = len(report.gpus)
        self.summary.setText(f"Found <b>{n}</b> graphics adapter{'s' if n != 1 else ''}. System memory: <b>{report.ram_gb:.0f} GB</b>.")
        best = default_gpu(report, m)
        for gpu in report.gpus:
            v = evaluate_gpu(gpu, m)
            card = Card()
            radio = QRadioButton(f"{gpu.name}")
            radio.setObjectName("cardtitle")
            radio.setEnabled(v.usable)
            self.group.addButton(radio)
            card.bind(radio)
            radio.toggled.connect(lambda on, gid=gpu.id, c=card: self._picked(on, gid, c))
            card.layout_.addWidget(radio)
            free = f", {gpu.free_gb:.1f} GB free" if gpu.free_gb is not None else ""
            backend = {"nvidia": "NVIDIA (CUDA)", "amd": f"AMD (ROCm{', ' + gpu.gfx if gpu.gfx else ''})"}.get(gpu.vendor, gpu.vendor)
            card.layout_.addWidget(label(f"{backend} &nbsp;|&nbsp; {gpu.total_gb:.1f} GB video memory{free}", "muted"))
            for r in v.reasons:
                card.layout_.addWidget(label(r, "bad" if not v.usable else "warn"))
            if v.usable and v.status == "ok":
                card.layout_.addWidget(label("Ready to use.", "good"))
            card.set_disabled_look(not v.usable)
            self.cards.addWidget(card)
            if best is not None and gpu.id == best.id:
                radio.setChecked(True)
        for e in report.errors:
            self.cards.addWidget(label(e, "warn"))
        if best is None:
            self.verdict.setText(
                "<b>No supported graphics card was found.</b> You need an NVIDIA RTX 20-series or newer, or an AMD Radeon RX 7000 series card, "
                "with at least 12 GB of video memory. If you just installed a driver, restart and scan again."
            )
            self.verdict.setObjectName("bad")
        else:
            others = len([g for g in report.gpus if evaluate_gpu(g, m).usable])
            self.verdict.setText("You have more than one usable card. The one you pick runs the image model; a second card can run the chat assistant." if others > 1 else "")
            self.verdict.setObjectName("muted")
        repolish(self.verdict)
        self.ok = best is not None
        self.changed.emit()

    def _picked(self, on: bool, gpu_id: str, card: Card) -> None:
        card.set_selected(on)
        if on:
            self.state.sel.gpu_id = gpu_id
            self.changed.emit()

    def can_advance(self) -> bool:
        return self.ok and bool(self.state.sel.gpu_id)


# ---------------------------------------------------------------------------
CONTENT_TEXT = {
    "standard": (
        "Standard (unmodified)",
        "The original models as released. They may refuse, blur or tone down explicit, graphic or violent requests, "
        "and can change the look of nude or revealing characters.",
    ),
    "uncensored": (
        "Uncensored",
        "Community versions with those restrictions removed, including for the chat assistant. They will generate what you ask for, "
        "so you are responsible for the content you create.",
    ),
}


class SettingsPage(Page):
    title = "Choose your options"
    subtitle = "Pick the image style and extras. Options your graphics card cannot run are greyed out."
    short = "Options"

    def __init__(self, state: WizardState):
        super().__init__(state)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll, 1)
        self.vram = VramPanel()
        outer.addWidget(self.vram)
        body = QWidget()
        scroll.setWidget(body)
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(40, 8, 40, 20)
        self.lay.setSpacing(10)
        self.built = False
        self.model_cards: dict[str, dict] = {}
        self.llm_rows: dict[str, dict] = {}

    def _section(self, text: str, hint: str = "") -> None:
        self.lay.addSpacing(10)
        self.lay.addWidget(label(text, "heading"))
        if hint:
            self.lay.addWidget(label(hint, "muted"))

    # -- build once ---------------------------------------------------------
    def _build(self) -> None:
        m = self.state.manifest
        self.lay.addWidget(label("Image style", "heading"))
        self.model_group = QButtonGroup(self)
        for mid, model in m.image_models.items():
            card = Card()
            radio = QRadioButton(model["title"])
            radio.setObjectName("cardtitle")
            self.model_group.addButton(radio)
            card.bind(radio)
            radio.toggled.connect(lambda on, k=mid: self._model_toggled(on, k))
            card.layout_.addWidget(radio)
            card.layout_.addWidget(label(model["tagline"], "muted"))
            good = "".join(f"<li>{s}</li>" for s in model["strengths"])
            bad = "".join(f"<li style='color:{MUTED}'>{s}</li>" for s in model["weaknesses"])
            card.layout_.addWidget(label(
                "<table width='100%' cellspacing='0'><tr>"
                f"<td width='50%' valign='top'><b style='color:{OK}'>Good at</b><ul style='margin:2px 0 0 -18px'>{good}</ul></td>"
                f"<td width='50%' valign='top'><b style='color:{MUTED}'>Weaker at</b><ul style='margin:2px 0 0 -18px'>{bad}</ul></td>"
                "</tr></table>"))
            note = label("", "warn")
            card.layout_.addWidget(note)
            combo: Optional[QComboBox] = None
            if model["variant_by"] == "choice":
                combo = QComboBox()
                for vk, v in model["variants"].items():
                    combo.addItem(v["label"], vk)
                combo.setCurrentIndex(combo.findData(model["default_variant"]))
                combo.currentIndexChanged.connect(self._collect)
                card.layout_.addWidget(label("Version", "caption"))
                card.layout_.addWidget(combo)
            self.lay.addWidget(card)
            self.model_cards[mid] = {"card": card, "radio": radio, "note": note, "combo": combo}

        self._section("Content filtering")
        self.content_group = QButtonGroup(self)
        self.content_radios: dict[str, QRadioButton] = {}
        content_row = QHBoxLayout()
        content_row.setSpacing(10)
        for key, (title, text) in CONTENT_TEXT.items():
            card = Card()
            r = QRadioButton(title)
            r.setObjectName("cardtitle")
            self.content_group.addButton(r)
            self.content_radios[key] = r
            card.bind(r)
            r.toggled.connect(lambda on, k=key, c=card: (c.set_selected(on), self._collect()))
            card.layout_.addWidget(r)
            card.layout_.addWidget(label(text, "muted"))
            card.layout_.addStretch(1)
            content_row.addWidget(card, 1)
        self.lay.addLayout(content_row)
        self.content_note = label("", "muted")
        self.lay.addWidget(self.content_note)
        self.content_radios["standard"].setChecked(True)

        self._section("Chat assistant (optional)",
                      "Type a plain-language description (\"a tired soldier in green fatigues\") and an on-device language model writes the prompt for you. "
                      "Without it, you edit the prompt boxes yourself.")
        self.llm_group = QButtonGroup(self)
        card = Card()
        self.llm_none = QRadioButton("No assistant: I will write the prompts myself")
        self.llm_none.setObjectName("cardtitle")
        self.llm_group.addButton(self.llm_none)
        card.bind(self.llm_none)
        self.llm_none.toggled.connect(lambda on, c=card: (c.set_selected(on), self._collect()))
        card.layout_.addWidget(self.llm_none)
        self.lay.addWidget(card)
        for size, llm in m.llms.items():
            card = Card()
            radio = QRadioButton()
            radio.setObjectName("cardtitle")
            self.llm_group.addButton(radio)
            card.bind(radio)
            radio.toggled.connect(lambda on, c=card: (c.set_selected(on), self._collect()))
            card.layout_.addWidget(radio)
            card.layout_.addWidget(label(llm["tagline"], "muted"))
            note = label("", "warn")
            card.layout_.addWidget(note)
            self.lay.addWidget(card)
            self.llm_rows[size] = {"card": card, "radio": radio, "note": note}
        self.llm_none.setChecked(True)

        self._section("Install location")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.dir_edit = QLineEdit(self.state.sel.install_dir)
        self.dir_edit.textChanged.connect(self._collect)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.dir_edit, 1)
        row.addWidget(browse)
        self.lay.addLayout(row)
        self.space_label = label("", "muted")
        self.lay.addWidget(self.space_label)

        self.adv = QWidget()
        al = QVBoxLayout(self.adv)
        al.setContentsMargins(0, 0, 0, 0)
        al.addWidget(label("Hugging Face access token (only needed if a download is refused):", "muted"))
        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.Password)
        self.token_edit.textChanged.connect(self._collect)
        al.addWidget(self.token_edit)
        self.lay.addWidget(make_disclosure("Advanced", self.adv))
        self.lay.addWidget(self.adv)
        self.lay.addStretch(1)
        self.built = True

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose install folder", self.dir_edit.text())
        if d:
            self.dir_edit.setText(str(Path(d) / "Eidolon") if any(Path(d).iterdir()) else d)

    # -- refresh --------------------------------------------------------------
    def on_enter(self) -> None:
        if not self.built:
            self._build()
        s, m = self.state, self.state.manifest
        gpu = s.report.by_id(s.sel.gpu_id)
        avail = model_availability(gpu, m)
        first_enabled: Optional[str] = None
        for mid, w in self.model_cards.items():
            a = avail[mid]
            w["radio"].setEnabled(a.enabled)
            w["card"].set_disabled_look(not a.enabled)
            w["note"].setText(a.note)
            w["note"].setObjectName("warn" if a.enabled else "bad")
            repolish(w["note"])
            if a.enabled and first_enabled is None:
                first_enabled = mid
        recommended = next((mid for mid, a in avail.items() if a.enabled and not a.warn), first_enabled)
        current = s.sel.image_model
        if not current or not avail[current].enabled:
            current = recommended
        if current:
            self.model_cards[current]["radio"].setChecked(True)
        self._refresh_dependent()
        self._collect()

    def _model_toggled(self, on: bool, mid: str) -> None:
        self.model_cards[mid]["card"].set_selected(on)
        if self.model_cards[mid]["combo"] is not None:
            self.model_cards[mid]["combo"].setEnabled(on)
        if on:
            self.state.sel.image_model = mid
            self._refresh_dependent()
            self._collect()

    def _refresh_dependent(self) -> None:
        s, m = self.state, self.state.manifest
        mid = s.sel.image_model
        if not mid or not hasattr(self, "content_note"):
            return
        self.content_note.setText(m.image_models[mid].get("content_note", ""))
        gpu = s.report.by_id(s.sel.gpu_id)
        content = "uncensored" if self.content_radios["uncensored"].isChecked() else "standard"
        avail = llm_availability(s.report, gpu, mid, m)
        for size, w in self.llm_rows.items():
            a = avail[size]
            llm = m.llms[size]
            w["radio"].setText(f"{llm['title']}: {llm['variants'][content]['label']}")
            w["radio"].setEnabled(a.enabled)
            w["card"].set_disabled_look(not a.enabled)
            w["note"].setText(a.note)
            w["note"].setObjectName("muted" if a.enabled else "bad")
            repolish(w["note"])
            if not a.enabled and w["radio"].isChecked():
                self.llm_none.setChecked(True)

    def _collect(self, *_args) -> None:
        if not self.built:
            return
        s, m = self.state, self.state.manifest
        sel = s.sel
        sel.content = "uncensored" if self.content_radios["uncensored"].isChecked() else "standard"
        combo = self.model_cards.get(sel.image_model, {}).get("combo")
        if combo is not None:
            sel.chroma_style = combo.currentData()
        sel.install_dir = self.dir_edit.text().strip()
        sel.hf_token = self.token_edit.text().strip()
        self._refresh_dependent()

        sel.llm_size = None
        if sel.image_model and s.report:
            avail = llm_availability(s.report, s.report.by_id(sel.gpu_id), sel.image_model, m)
            for size, w in self.llm_rows.items():
                if w["radio"].isChecked() and avail[size].enabled:
                    sel.llm_size = size
                    sel.llm_placement = avail[size].placement

        if sel.image_model and s.report and sel.gpu_id:
            self.vram.show_estimates(estimate_cards(sel, s.report, m))

        if sel.image_model and sel.install_dir:
            gpu = s.report.by_id(sel.gpu_id)
            plan = build_plan(sel, m, gpu.vendor)
            free = disk_free_gb(Path(sel.install_dir))
            ok = free >= plan.disk_required_gb
            self.space_label.setText(
                f"Needs about <b>{plan.disk_required_gb:.0f} GB</b> of disk space (download: {plan.download_bytes / 1024**3:.0f} GB). "
                f"Free on this drive: {free:.0f} GB." + ("" if ok else " <b>Not enough space.</b>")
            )
            self.space_label.setObjectName("muted" if ok else "bad")
            repolish(self.space_label)
        self.changed.emit()

    def can_advance(self) -> bool:
        sel = self.state.sel
        if not self.built or not sel.image_model or not sel.install_dir:
            return False
        gpu = self.state.report.by_id(sel.gpu_id)
        plan = build_plan(sel, self.state.manifest, gpu.vendor)
        return disk_free_gb(Path(sel.install_dir)) >= plan.disk_required_gb


# ---------------------------------------------------------------------------
class LicensePage(Page):
    title = "Licenses"
    subtitle = "The models you chose come with their own terms. Please read and accept them."
    short = "Licenses"

    def __init__(self, state: WizardState):
        super().__init__(state)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(40, 8, 40, 16)
        self.lay.setSpacing(10)
        self.checks: list[tuple[str, QCheckBox]] = []

    def on_enter(self) -> None:
        clear_layout(self.lay)
        self.checks.clear()
        sel = self.state.sel
        for lic in self.state.manifest.licenses:
            applies = lic.get("applies_to")
            if applies and sel.image_model not in applies:
                continue
            card = Card()
            card.layout_.addWidget(label(f"<b>{lic['title']}</b>"))
            card.layout_.addWidget(label(lic["summary"], "muted"))
            link = label(f"<a href='{lic['url']}'>Read the full license</a>")
            link.setOpenExternalLinks(True)
            card.layout_.addWidget(link)
            cb = QCheckBox("I have read and accept these terms")
            cb.toggled.connect(lambda _on: self.changed.emit())
            card.layout_.addWidget(cb)
            self.lay.addWidget(card)
            self.checks.append((lic["id"], cb))
        self.lay.addStretch(1)
        self.changed.emit()

    def can_advance(self) -> bool:
        ok = bool(self.checks) and all(cb.isChecked() for _id, cb in self.checks)
        if ok:
            self.state.sel.accepted_licenses = [i for i, _cb in self.checks]
        return ok


# ---------------------------------------------------------------------------
class ReviewPage(Page):
    title = "Ready to install"
    subtitle = "Check the summary, then start the installation."
    short = "Review"
    next_text = "Install"

    def __init__(self, state: WizardState):
        super().__init__(state)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 8, 40, 16)
        card = Card()
        card.layout_.setContentsMargins(20, 16, 20, 16)
        self.view = QTextBrowser()
        self.view.setObjectName("flat")
        card.layout_.addWidget(self.view)
        lay.addWidget(card, 1)

    def on_enter(self) -> None:
        s = self.state
        m = s.manifest
        gpu = s.report.by_id(s.sel.gpu_id)
        model = m.image_models[s.sel.image_model]
        vkey = s.sel.variant_key(m)
        plan = build_plan(s.sel, m, gpu.vendor)
        content = CONTENT_TEXT[s.sel.content][0]
        assistant = "None"
        if s.sel.llm_size:
            assistant = m.llms[s.sel.llm_size]["variants"][s.sel.content]["label"]
        verdict = evaluate_gpu(gpu, m)
        warnings = "".join(f"<p style='color:{WARN}'>{r}</p>" for r in verdict.reasons)
        backend = "NVIDIA CUDA" if gpu.vendor == "nvidia" else "AMD ROCm"
        rows = [
            ("Graphics card", f"{gpu.name} ({gpu.total_gb:.0f} GB), {backend}"),
            ("Image style", f"{model['title']}: {model['variants'][vkey]['label']}"),
            ("Content filtering", content),
            ("Chat assistant", assistant),
            ("Install folder", s.sel.install_dir),
            ("Video memory at peak", "; ".join(
                f"{c.gpu.name}: about {c.total_gb:.1f} of {c.capacity_gb:.0f} GB" for c in estimate_cards(s.sel, s.report, m))),
            ("Download size", f"{plan.download_bytes / 1024**3:.1f} GB"),
            ("Disk space needed", f"{plan.disk_required_gb:.0f} GB"),
        ]
        table = "".join(
            f"<tr><td width='28%' style='padding:7px 16px 7px 0; color:{MUTED}'>{k}</td><td style='padding:7px 0; color:{TEXT}'>{v}</td></tr>"
            for k, v in rows)
        sim = f"<p style='color:{WARN}'><b>Simulation:</b> nothing will actually be installed.</p>" if s.dry_run else ""
        self.view.setHtml(f"{sim}<table width='100%' cellspacing='0'>{table}</table>{warnings}"
                          f"<p style='color:{MUTED}'>Installation can take a while. You can leave this window open and do something else.</p>")


# ---------------------------------------------------------------------------
class _InstallWorker(QThread):
    progress = Signal(float, str, str)
    log = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, engine: InstallEngine):
        super().__init__()
        self.engine = engine
        self.engine._on_progress = lambda f, step, detail: self.progress.emit(f, step, detail)
        self.engine._on_log = lambda line: self.log.emit(line)

    def run(self) -> None:
        try:
            self.succeeded.emit(self.engine.run())
        except Cancelled:
            self.cancelled.emit()
        except InstallError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # unexpected: show something readable and keep the log
            self.failed.emit(f"Unexpected error: {exc}")


class InstallPage(Page):
    title = "Installing"
    subtitle = "Please keep this window open."
    short = "Install"
    done = Signal()

    def __init__(self, state: WizardState):
        super().__init__(state)
        self.worker: Optional[_InstallWorker] = None
        self.cancel_event = threading.Event()
        self.finished_ok = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 24, 40, 16)
        lay.setSpacing(10)
        self.step = label("Starting...", "heading")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.detail = label("", "muted")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.toggle = make_disclosure("Show details", self.log_view)
        lay.addWidget(self.step)
        lay.addWidget(self.bar)
        lay.addWidget(self.detail)
        lay.addSpacing(8)
        lay.addWidget(self.toggle)
        lay.addWidget(self.log_view, 1)
        filler = QWidget()  # takes the spare height while the log is hidden
        self.toggle.toggled.connect(lambda on: filler.setVisible(not on))
        lay.addWidget(filler, 1)

    def on_enter(self) -> None:
        s = self.state
        self.cancel_event.clear()
        engine = InstallEngine(s.sel, s.manifest, s.report, dry_run=s.dry_run, cancel=self.cancel_event)
        self.worker = _InstallWorker(engine)
        self.worker.progress.connect(self._progress)
        self.worker.log.connect(self._log)
        self.worker.succeeded.connect(lambda r: self._done(result=r))
        self.worker.failed.connect(lambda e: self._done(error=e))
        self.worker.cancelled.connect(lambda: self._done(cancelled=True))
        self.worker.start()

    def request_cancel(self) -> None:
        self.cancel_event.set()
        self.step.setText("Cancelling...")

    def _progress(self, frac: float, step: str, detail: str) -> None:
        self.bar.setValue(int(frac * 1000))
        self.step.setText(step)
        if detail:
            self.detail.setText(detail)

    def _log(self, line: str) -> None:
        self.state.log.append(line)
        self.log_view.appendPlainText(line)

    def _done(self, result: Optional[InstallResult] = None, error: Optional[str] = None, cancelled: bool = False) -> None:
        self.state.result, self.state.error, self.state.cancelled = result, error, cancelled
        self.finished_ok = True
        self.changed.emit()
        self.done.emit()


class FinishPage(Page):
    title = "All done"
    short = "Finish"
    next_text = "Finish"

    def __init__(self, state: WizardState):
        super().__init__(state)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 24, 40, 16)
        lay.setSpacing(10)
        self.heading = label("", "heading")
        heading_font = self.heading.font()
        heading_font.setPointSize(15)
        heading_font.setBold(True)
        self.heading.setFont(heading_font)
        self.body = label("")
        for lab in (self.heading, self.body):
            lab.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.launch = QCheckBox("Open Eidolon now")
        self.launch.setChecked(True)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.show_log = make_disclosure("Show log", self.log_view)
        lay.addWidget(self.heading)
        lay.addWidget(self.body)
        lay.addSpacing(6)
        lay.addWidget(self.launch)
        row = QHBoxLayout()
        row.addWidget(self.show_log)
        row.addStretch(1)
        self.open_folder = QPushButton("Open install folder")
        self.open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.state.sel.install_dir)))
        row.addWidget(self.open_folder)
        lay.addLayout(row)
        lay.addWidget(self.log_view, 1)
        filler = QWidget()  # takes the spare height while the log is hidden
        self.show_log.toggled.connect(lambda on: filler.setVisible(not on))
        lay.addWidget(filler, 1)

    def on_enter(self) -> None:
        s = self.state
        self.log_view.setPlainText("\n".join(s.log))
        if s.result is not None:
            self.title = "All done"
            self.heading.setText("Setup finished successfully." if not s.dry_run else "Simulation finished.")
            self.heading.setObjectName("good")
            text = "Use the <b>Eidolon</b> shortcut on your desktop or Start menu." if not s.dry_run else "No files were changed."
            if s.result.warnings:
                text += "<br><br><b>Please note:</b><ul>" + "".join(f"<li>{w}</li>" for w in s.result.warnings) + "</ul>"
            self.body.setText(text)
            self.launch.setVisible(not s.dry_run)
        elif s.cancelled:
            self.heading.setText("Setup was cancelled.")
            self.heading.setObjectName("warn")
            self.body.setText("Downloaded files are kept, so running setup again will resume where it stopped.")
            self.launch.setVisible(False)
        else:
            self.heading.setText("Setup could not finish.")
            self.heading.setObjectName("bad")
            self.body.setText(f"{s.error}<br><br>Run setup again to resume. Open the log below for details.")
            self.launch.setVisible(False)
        repolish(self.heading)


# ---------------------------------------------------------------------------
class WizardWindow(QMainWindow):
    def __init__(self, state: WizardState):
        super().__init__()
        self.state = state
        self.setWindowTitle(f"{APP_TITLE}  {__version__}")
        self.resize(1080, 820)
        self.setMinimumSize(900, 680)
        self.pages: list[Page] = [WelcomePage(state), ScanPage(state), SettingsPage(state), LicensePage(state),
                                  ReviewPage(state), InstallPage(state), FinishPage(state)]
        self.index = 0

        root = QWidget()
        root.setObjectName("page")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(230)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(28, 30, 20, 24)
        sl.addWidget(label("Eidolon", "brand"))
        sl.addWidget(label(f"Setup {__version__}", "caption"))
        sl.addSpacing(30)
        self.stepper = Stepper([p.short for p in self.pages])
        sl.addWidget(self.stepper)
        sl.addStretch(1)
        h.addWidget(side)

        main = QWidget()
        v = QVBoxLayout(main)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        h.addWidget(main, 1)

        header = QWidget()
        hl = QVBoxLayout(header)
        hl.setContentsMargins(40, 30, 40, 14)
        hl.setSpacing(4)
        self.step_label = label("", "eyebrow")
        self.title_label = label("", "title")
        self.subtitle_label = label("", "subtitle")
        hl.addWidget(self.step_label)
        hl.addWidget(self.title_label)
        hl.addWidget(self.subtitle_label)
        v.addWidget(header)

        self.stack = QStackedWidget()
        for p in self.pages:
            self.stack.addWidget(p)
            p.changed.connect(self._update_buttons)
        v.addWidget(self.stack, 1)

        footer = QFrame()
        footer.setObjectName("footer")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(40, 14, 40, 14)
        fl.setSpacing(8)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("ghost")
        self.back_btn = QPushButton("Back")
        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("primary")
        self.next_btn.setMinimumWidth(120)
        self.cancel_btn.clicked.connect(self.close)
        self.back_btn.clicked.connect(self.back)
        self.next_btn.clicked.connect(self.next)
        fl.addWidget(self.cancel_btn)
        fl.addStretch(1)
        fl.addWidget(self.back_btn)
        fl.addWidget(self.next_btn)
        v.addWidget(footer)
        self.pages[5].done.connect(lambda: self.go(len(self.pages) - 1))
        self.go(0)

    def go(self, i: int) -> None:
        self.index = i
        page = self.pages[i]
        self.stack.setCurrentIndex(i)
        self.stepper.set_index(i)
        self.title_label.setText(page.title)
        self.subtitle_label.setText(page.subtitle)
        self.step_label.setText(f"STEP {i + 1} OF {len(self.pages)}")
        page.on_enter()
        if isinstance(page, FinishPage):
            self.title_label.setText(page.title)
            self.subtitle_label.setText("")
        self._update_buttons()

    def _update_buttons(self) -> None:
        page = self.pages[self.index]
        installing = isinstance(page, InstallPage) and not page.finished_ok
        finished = isinstance(page, FinishPage)
        self.back_btn.setVisible(self.index > 0 and not isinstance(page, (InstallPage, FinishPage)))
        self.cancel_btn.setVisible(not finished)
        self.next_btn.setText(page.next_text)
        if isinstance(page, InstallPage):
            self.next_btn.setText("Next")
            self.next_btn.setEnabled(page.finished_ok)
            self.cancel_btn.setEnabled(installing)
        else:
            self.next_btn.setEnabled(page.can_advance())

    def next(self) -> None:
        page = self.pages[self.index]
        if isinstance(page, FinishPage):
            result = self.state.result
            if result is not None and not self.state.dry_run and page.launch.isChecked():
                try:
                    os.startfile(str(result.launcher))
                except OSError:
                    pass
            self.close()
            return
        if isinstance(page, InstallPage):
            self.go(self.index + 1)
            return
        self.go(self.index + 1)

    def back(self) -> None:
        if self.index > 0:
            self.go(self.index - 1)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        page = self.pages[self.index]
        if isinstance(page, InstallPage) and not page.finished_ok:
            if QMessageBox.question(self, "Cancel setup", "Stop the installation? Downloaded files are kept so you can resume later.") != QMessageBox.Yes:
                event.ignore()
                return
            page.request_cancel()
            if page.worker is not None:
                page.worker.wait(15000)
        event.accept()


def run_wizard(manifest: Manifest, simulate: Optional[str] = None) -> int:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    win = WizardWindow(WizardState(manifest, simulate))
    win.show()
    apply_window_chrome(win)
    return app.exec()
