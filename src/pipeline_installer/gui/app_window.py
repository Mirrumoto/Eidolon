"""The desktop app shown after installation: chat (optional), prompt editor, generate."""
from __future__ import annotations

import html
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import __version__
from ..compat import Availability
from ..config import InstallConfig
from ..hardware import detect_hardware
from ..manifest import Manifest
from ..runtime.glb import load_glb
from ..runtime.llm import LlmClient, LlmError, is_unavailable
from ..runtime.orchestrator import Cancelled, PipelineError, RunResult, run_pipeline
from ..runtime.prompts import RESOLUTIONS, CharacterSpec, build_prompts, example_prompts
from ..runtime.progress import Snapshot
from ..runtime.services import ServiceManager
from ..updates import check_for_updates
from ..vram import best_resolution, resolution_options
from .model_dialog import ModelDialog
from .model_view import ModelView
from .styles import ACCENT, ELEV, ERR, FAINT, MUTED, OK, TEXT, WARN, apply_theme, apply_window_chrome, repolish
from .widgets import ImageView, make_disclosure

APP_TITLE = "Eidolon"
RESOLUTION_NAME = {"standard": "Standard", "large": "Large"}
RESOLUTION_TEXT = {
    "standard": "Faster, uses less video memory.",
    "large": "More detail, needs more video memory.",
}
STATE_COLOR = {"ready": OK, "starting": ACCENT, "failed": ERR, "off": MUTED}


class FuncWorker(QThread):
    ok = Signal(object)
    err = Signal(str)

    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            self.ok.emit(self.fn())
        except Cancelled:
            self.err.emit("Cancelled.")
        except (PipelineError, LlmError, RuntimeError) as exc:
            self.err.emit(str(exc))
        except Exception as exc:
            self.err.emit(f"Unexpected error: {exc}")


class MainWindow(QMainWindow):
    status_text = Signal(str)
    progress_signal = Signal(object)

    def __init__(self, cfg: InstallConfig):
        super().__init__()
        self.cfg = cfg
        self.services = ServiceManager(cfg)
        self.llm = LlmClient(cfg.llm_url) if cfg.llm else None
        self.spec: Optional[CharacterSpec] = None
        self.workers: list[FuncWorker] = []
        self.cancel = threading.Event()
        self.last: Optional[RunResult] = None
        self.model_view: Optional[ModelView] = None
        self.ready = False
        self.generating = False
        self.shown_style = cfg.prompt_style
        self.manifest = Manifest.load()
        self.gpu_total_gb = self._gpu_total()
        self.res_options = self._resolution_options()
        self.resolution_key = best_resolution(self.res_options)
        self.llm_state = "starting" if self.llm else "off"  # starting | ready | failed
        self.comfy_state = "starting"
        self.chat_queue: list[str] = []
        self.chat_busy = False
        self._inflight: Optional[tuple[str, int]] = None
        self._told_waiting = False
        self.workflow: dict = json.loads(cfg.workflow_path.read_text(encoding="utf-8")) if cfg.workflow_path.is_file() else {}
        self.canvas = RESOLUTIONS[self.resolution_key]
        self.setWindowTitle(APP_TITLE)
        self.resize(1360, 840)
        self.setMinimumSize(1020, 700)

        root = QWidget()
        root.setObjectName("page")
        self.setCentralWidget(root)
        col = QVBoxLayout(root)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self._header())
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        panels = ([self._chat_panel()] if self.llm else []) + [self._editor_panel(), self._preview_panel()]
        for panel in panels:
            split.addWidget(panel)
        for i in range(len(panels) - 1):
            split.setStretchFactor(i, 0)
        split.setStretchFactor(len(panels) - 1, 1)
        split.setSizes(([380] if self.llm else []) + [440, 540])
        col.addWidget(split, 1)
        self.statusBar().setSizeGripEnabled(False)
        self.status_text.connect(self._set_status)
        self.progress_signal.connect(self._on_progress)

        self._update_service_label()
        self._run_async(self._start_comfy, self._comfy_ready, self._comfy_failed)
        if self.llm:  # start the assistant right away, in parallel with the image engine
            self._run_async(self._start_llm, self._llm_ready, self._llm_failed)

    # -- hardware / resolution ------------------------------------------------
    def _gpu_total(self) -> float:
        if self.cfg.gpu.vram_total_gb > 0:
            return self.cfg.gpu.vram_total_gb
        try:  # installs made before the size was recorded
            report = detect_hardware(self.manifest.data["amd_name_to_gfx"])
            return next((g.total_gb for g in report.gpus if g.name == self.cfg.gpu.name), 0.0)
        except Exception:
            return 0.0

    def _resolution_options(self) -> dict[str, Availability]:
        if self.gpu_total_gb <= 0:
            return {k: Availability(True, "Your video memory could not be read, so this size is not checked.") for k in RESOLUTIONS}
        return resolution_options(self.manifest, self.cfg.image_model, self.cfg.variant, self.gpu_total_gb)

    # -- layout ---------------------------------------------------------------
    def _header(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("header")
        row = QHBoxLayout(bar)
        row.setContentsMargins(24, 10, 16, 10)
        brand = QLabel(APP_TITLE)
        brand.setObjectName("brand")
        self.svc_label = QLabel("")
        self.svc_label.setTextFormat(Qt.RichText)
        self.svc_label.setObjectName("muted")
        self.model_btn = QPushButton(self._model_button_text())
        self.model_btn.setObjectName("ghost")
        self.model_btn.setToolTip("Install other image models and switch between them")
        self.model_btn.clicked.connect(self._open_models)
        more = QPushButton("•••")
        more.setObjectName("ghost")
        more.setToolTip("Folders, updates and about")
        more.setMenu(self._build_menu(more))
        row.addWidget(brand)
        row.addStretch(1)
        row.addWidget(self.svc_label)
        row.addSpacing(8)
        row.addWidget(self.model_btn)
        row.addWidget(more)
        return bar

    def _model_label(self) -> str:
        return self.manifest.image_models[self.cfg.image_model]["variants"][self.cfg.variant]["label"]

    def _model_button_text(self) -> str:
        return f"Model: {self._model_label()}  \u25be"

    def _build_menu(self, parent: QWidget) -> QMenu:
        menu = QMenu(parent)
        models = QAction("Image models...", menu)
        models.triggered.connect(self._open_models)
        menu.addAction(models)
        menu.addSeparator()
        for text, fn in (
            ("Open output folder", lambda: self._open_path(self.cfg.comfy_dir / "output")),
            ("Open install folder", lambda: self._open_path(self.cfg.root)),
            ("Open logs", lambda: self._open_path(self.cfg.logs_dir)),
        ):
            act = QAction(text, menu)
            act.triggered.connect(fn)
            menu.addAction(act)
        menu.addSeparator()
        upd = QAction("Check for updates...", menu)
        upd.triggered.connect(self._check_updates)
        about = QAction("About", menu)
        about.triggered.connect(lambda: QMessageBox.about(
            self, APP_TITLE,
            f"{APP_TITLE} {__version__}\nImage model: {self.cfg.image_model} ({self.cfg.variant})\nGraphics card: {self.cfg.gpu.name}"
            + (f"\nAssistant: {self.cfg.llm.label}" if self.cfg.llm else "")))
        menu.addAction(upd)
        menu.addAction(about)
        return menu

    def _chat_panel(self) -> QWidget:
        w = QFrame()
        w.setObjectName("panel")
        w.setMinimumWidth(300)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(8)
        title = QLabel("Describe your character")
        title.setObjectName("heading")
        self.llm_status = QLabel("")
        self.llm_status.setWordWrap(True)
        self.chat = QTextBrowser()
        self.chat.setObjectName("flat")
        self.chat.setOpenLinks(False)
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("A tired soldier in his forties with a short beard...")
        self.chat_input.returnPressed.connect(self._send_chat)
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(self._send_chat)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.chat_input, 1)
        row.addWidget(self.send_btn)
        lay.addWidget(title)
        lay.addWidget(self.llm_status)
        lay.addSpacing(6)
        lay.addWidget(self.chat, 1)
        lay.addLayout(row)
        self._refresh_llm_status()
        self._chat_add("Assistant", "Hi! Describe the character you want and I will write the prompts. "
                                    "Then ask for changes, like \"make her older\" or \"give her a red jacket\".")
        return w

    def _editor_panel(self) -> QWidget:
        w = QFrame()
        w.setObjectName("panel")
        w.setMinimumWidth(380)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(8)
        title = QLabel("Prompts")
        title.setObjectName("heading")
        lay.addWidget(title)
        if not self.llm:
            hint = QLabel("An example is loaded. Change the character details, then press Generate. "
                          "The parts that control the three-view layout are already included.")
            hint.setObjectName("muted")
            hint.setWordWrap(True)
            lay.addWidget(hint)
        pos, neg = example_prompts(self.cfg.prompt_style, self.canvas)
        lay.addSpacing(4)
        lay.addWidget(self._caption("What to draw"))
        self.pos_edit = QPlainTextEdit(pos)
        self.pos_edit.setMinimumHeight(120)
        lay.addWidget(self.pos_edit, 1)

        lay.addSpacing(6)
        lay.addWidget(self._caption("Sheet size"))
        self.res_group = QButtonGroup(self)
        self.res_buttons: dict[str, QPushButton] = {}
        self.res_note = QLabel("")
        self.res_note.setObjectName("muted")
        self.res_note.setTextFormat(Qt.RichText)
        self.res_note.setWordWrap(True)
        seg = QHBoxLayout()
        seg.setSpacing(8)
        self.neg_edit = QPlainTextEdit(neg)  # created before the buttons: toggling a size rewrites both prompts
        for key, (rw, rh) in RESOLUTIONS.items():
            opt = self.res_options[key]
            rb = QPushButton(f"{RESOLUTION_NAME[key]}  \u00b7  {rw} \u00d7 {rh}")
            rb.setObjectName("seg")
            rb.setCheckable(True)
            rb.setEnabled(opt.enabled)
            rb.setToolTip(opt.note)
            rb.setCursor(Qt.PointingHandCursor)
            self.res_group.addButton(rb)
            self.res_buttons[key] = rb
            seg.addWidget(rb, 1)
            rb.toggled.connect(lambda on, k=key: on and self._resolution_changed(k))
        lay.addLayout(seg)
        lay.addWidget(self.res_note)
        self.res_buttons[self.resolution_key].setChecked(True)

        adv = QWidget()
        al = QVBoxLayout(adv)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(8)
        al.addWidget(self._caption("What to avoid"))
        self.neg_edit.setMinimumHeight(90)
        self.neg_edit.setMaximumHeight(130)
        al.addWidget(self.neg_edit)
        self.neg_note = QLabel("Z-Image-Turbo ignores the negative prompt. Put everything you want in the positive prompt.")
        self.neg_note.setObjectName("warn")
        self.neg_note.setWordWrap(True)
        self.neg_note.setVisible(self.cfg.image_model == "zimage")
        al.addWidget(self.neg_note)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self._caption("Seed"))
        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("random")
        self.seed_edit.setMaximumWidth(150)
        row.addWidget(self.seed_edit)
        row.addStretch(1)
        reset = QPushButton("Reset to example")
        reset.setObjectName("ghost")
        reset.clicked.connect(self._reset_example)
        row.addWidget(reset)
        al.addLayout(row)
        lay.addWidget(make_disclosure("Advanced", adv))
        lay.addWidget(adv)

        lay.addSpacing(6)
        self.gen_btn = QPushButton("Generate 3D model")
        self.gen_btn.setObjectName("primary")
        self.gen_btn.setEnabled(False)
        self.gen_btn.clicked.connect(self._generate)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel)
        brow = QHBoxLayout()
        brow.setSpacing(8)
        brow.addWidget(self.gen_btn, 1)
        brow.addWidget(self.cancel_btn)
        lay.addLayout(brow)
        return w

    def _preview_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)
        title = QLabel("Character sheet")
        title.setObjectName("heading")
        lay.addWidget(title)

        stage = QFrame()
        stage.setObjectName("stage")
        sl = QVBoxLayout(stage)
        sl.setContentsMargins(4, 4, 4, 4)
        self.preview_stack = QStackedWidget()
        self.image_view = ImageView("No preview yet", "Your character sheet will appear here once it is generated.")
        self.image_view.clicked.connect(lambda: self.last and self.last.image_files and self._open_path(self.last.image_files[0]))
        self.preview_stack.addWidget(self.image_view)
        self.preview_stack.addWidget(self._progress_page())
        sl.addWidget(self.preview_stack)
        lay.addWidget(stage, 3)

        lay.addWidget(self._caption("3D model  \u00b7  drag to turn, scroll to zoom, double-click to reset"))
        model_stage = QFrame()
        model_stage.setObjectName("stage")
        model_stage.setMinimumHeight(220)
        ml = QVBoxLayout(model_stage)
        ml.setContentsMargins(4, 4, 4, 4)
        self.model_stack = QStackedWidget()
        self.model_note = QLabel("The 3D model will spin here once it is generated.")
        self.model_note.setObjectName("muted")
        self.model_note.setAlignment(Qt.AlignCenter)
        self.model_note.setWordWrap(True)
        self.model_stack.addWidget(self.model_note)
        ml.addWidget(self.model_stack)
        lay.addWidget(model_stage, 2)

        self.result_label = QLabel("")
        self.result_label.setTextFormat(Qt.RichText)
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.result_label)

        orow = QHBoxLayout()
        orow.setSpacing(8)
        self.open_model = QPushButton("Open 3D model")
        self.open_sheet = QPushButton("Open sheet")
        self.open_folder = QPushButton("Output folder")
        for b in (self.open_model, self.open_sheet, self.open_folder):
            b.setEnabled(False)
        orow.addStretch(1)
        for b in (self.open_folder, self.open_sheet, self.open_model):
            orow.addWidget(b)
        self.open_model.clicked.connect(lambda: self.last and self._open_path(self.last.glb_files[0]))
        self.open_sheet.clicked.connect(lambda: self.last and self.last.image_files and self._open_path(self.last.image_files[0]))
        self.open_folder.clicked.connect(lambda: self._open_path(self.cfg.comfy_dir / "output"))
        self.open_folder.setEnabled(True)
        lay.addLayout(orow)
        return w

    def _progress_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        inner = QWidget()
        inner.setMinimumWidth(400)
        inner.setMaximumWidth(460)
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        eyebrow = QLabel("GENERATING")
        eyebrow.setObjectName("eyebrow")
        self.stage_label = QLabel("")
        self.stage_label.setObjectName("heading")
        self.stage_label.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("muted")
        self.idle_label = QLabel("")
        self.idle_label.setObjectName("warn")
        self.idle_label.setWordWrap(True)
        self.idle_label.setVisible(False)
        self.checklist = QLabel("")
        self.checklist.setTextFormat(Qt.RichText)
        self.checklist.setWordWrap(False)
        for item in (eyebrow, self.stage_label, self.bar, self.detail_label, self.idle_label):
            lay.addWidget(item)
        lay.addSpacing(10)
        lay.addWidget(self.checklist)
        outer.addStretch(1)
        outer.addWidget(inner, 0, Qt.AlignHCenter)
        outer.addStretch(1)
        return page

    @staticmethod
    def _caption(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("caption")
        return lab

    def _refresh_res_note(self) -> None:
        lines = [RESOLUTION_TEXT[self.resolution_key]]
        for key, opt in self.res_options.items():
            if opt.note and (not opt.enabled or opt.warn or key == self.resolution_key):
                color = MUTED if opt.enabled and not opt.warn else WARN
                lines.append(f"<span style='color:{color}'>{html.escape(RESOLUTION_NAME[key])}: {html.escape(opt.note)}</span>")
        self.res_note.setText("<br>".join(lines))

    # -- helpers --------------------------------------------------------------
    def _run_async(self, fn: Callable[[], Any], ok: Callable[[Any], None], err: Callable[[str], None]) -> None:
        worker = FuncWorker(fn)
        worker.ok.connect(ok)
        worker.err.connect(err)
        worker.finished.connect(lambda w=worker: self.workers.remove(w) if w in self.workers else None)
        self.workers.append(worker)
        worker.start()

    def _set_status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    @staticmethod
    def _open_path(path: Path) -> None:
        if path.exists():
            os.startfile(str(path))

    def _chat_add(self, who: str, text: str) -> None:
        if who == "You":
            body = (f"<p style='color:{MUTED}; font-size:8pt; margin:16px 0 4px 0'>YOU</p>"
                    f"<table width='100%' cellspacing='0' cellpadding='10'><tr><td bgcolor='{ELEV}'>{html.escape(text)}</td></tr></table>")
        else:
            body = (f"<p style='color:{ACCENT}; font-size:8pt; margin:16px 0 4px 0'>ASSISTANT</p>"
                    f"<p style='margin:0'>{text}</p>")
        self.chat.append(body)

    def _resolution_changed(self, key: str) -> None:
        old_w, old_h = self.canvas
        self.resolution_key = key
        self.canvas = RESOLUTIONS[key]
        new_w, new_h = self.canvas
        for edit in (self.pos_edit, self.neg_edit):  # keep the frame size in the prompt text in step
            text = edit.toPlainText()
            if f"{old_w}x{old_h} frame" in text:
                edit.setPlainText(text.replace(f"{old_w}x{old_h} frame", f"{new_w}x{new_h} frame"))
        self._refresh_res_note()

    # -- image models ---------------------------------------------------------
    def _open_models(self) -> None:
        if self.generating:
            QMessageBox.information(self, APP_TITLE, "Wait for the current model to finish (or cancel it) before switching image models.")
            return
        dlg = ModelDialog(self.cfg, self.manifest, self.gpu_total_gb, self)
        dlg.switched.connect(self._model_switched)
        dlg.exec()

    def _model_switched(self) -> None:
        """The install config and workflow file already describe the new model; bring the screen in line."""
        old_style, self.shown_style = self.shown_style, self.cfg.prompt_style
        if self.shown_style != old_style:  # each model family is prompted differently
            pos, neg = build_prompts(self.spec, self.cfg.prompt_style, self.canvas) if self.spec else example_prompts(self.cfg.prompt_style, self.canvas)
            self.pos_edit.setPlainText(pos)
            self.neg_edit.setPlainText(neg)
        self.workflow = json.loads(self.cfg.workflow_path.read_text(encoding="utf-8"))
        self.res_options = self._resolution_options()
        for key, rb in self.res_buttons.items():
            rb.setEnabled(self.res_options[key].enabled)
            rb.setToolTip(self.res_options[key].note)
        key = self.resolution_key if self.res_options[self.resolution_key].enabled else best_resolution(self.res_options)
        self.res_buttons[key].setChecked(True)
        self._refresh_res_note()
        self.neg_note.setVisible(self.cfg.image_model == "zimage")
        self.model_btn.setText(self._model_button_text())
        self.statusBar().showMessage(f"Switched to {self._model_label()}.", 8000)

    # -- services -------------------------------------------------------------
    def _update_service_label(self) -> None:
        parts = [("Image engine", self.comfy_state)]
        if self.llm:
            parts.append(("Assistant", self.llm_state))
        self.svc_label.setText("&nbsp;&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{STATE_COLOR.get(state, MUTED)}'>&#9679;</span>&nbsp;{name}: {state}" for name, state in parts))

    def _start_comfy(self) -> bool:
        self.services.start_comfy()
        return True

    def _comfy_ready(self, _r: Any) -> None:
        self.ready = True
        self.comfy_state = "ready"
        self._update_service_label()
        self.gen_btn.setEnabled(True)

    def _comfy_failed(self, msg: str) -> None:
        self.comfy_state = "failed"
        self._update_service_label()
        QMessageBox.warning(self, APP_TITLE, f"{msg}\n\nOpen File > Open logs for details.")

    def _start_llm(self) -> bool:
        self.services.start_llm()
        return True

    def _llm_ready(self, _r: Any) -> None:
        self.llm_state = "ready"
        self._told_waiting = False
        self._update_service_label()
        self._refresh_llm_status()
        self._pump_chat()

    def _llm_failed(self, msg: str) -> None:
        self.llm_state = "failed"
        self.chat_queue.clear()
        self._update_service_label()
        self._refresh_llm_status()
        self._chat_add("Assistant", f"<span style='color:{ERR}'>I could not start: {msg}</span><br>"
                                    "You can still edit the prompts and press Generate. Restart Eidolon to try the assistant again.")

    def _refresh_llm_status(self) -> None:
        if self.llm_state == "starting":
            text, name = "Assistant is starting up. This can take up to a minute. You can type now and I will answer when ready.", "warn"
        elif self.llm_state == "failed":
            text, name = "Assistant unavailable. Use the prompt boxes instead.", "bad"
        elif self.chat_busy:
            text, name = "Assistant is thinking...", "muted"
        else:
            text, name = "Assistant ready.", "good"
        self.llm_status.setText(text)
        self.llm_status.setObjectName(name)
        repolish(self.llm_status)

    # -- chat -----------------------------------------------------------------
    def _send_chat(self) -> None:
        text = self.chat_input.text().strip()
        if not text or not self.llm:
            return
        self.chat_input.clear()
        self._chat_add("You", text)
        if self.llm_state == "failed":
            self._chat_add("Assistant", "I am not available right now. Please edit the prompts instead.")
            return
        self.chat_queue.append(text)
        if self.llm_state == "starting" and not self._told_waiting:
            self._told_waiting = True
            self._chat_add("Assistant", "<i>I am still starting up. I will answer your message as soon as I am ready.</i>")
        self._pump_chat()

    def _pump_chat(self, retry: Optional[tuple[str, int]] = None) -> None:
        """Send the next queued message once the assistant is up and idle."""
        if self.chat_busy or self.llm_state != "ready" or not self.llm:
            return
        if retry is not None:
            text, attempts = retry
        elif self.chat_queue:
            text, attempts = self.chat_queue.pop(0), 0
        else:
            return
        self.chat_busy = True
        self._inflight = (text, attempts)
        self._refresh_llm_status()
        previous = self.spec
        self._run_async(lambda: self.llm.extract_spec(text, previous), self._chat_ok, self._chat_err)

    def _chat_ok(self, spec: CharacterSpec) -> None:
        self.chat_busy = False
        self._inflight = None
        self.spec = spec
        pos, neg = build_prompts(spec, self.cfg.prompt_style, self.canvas)
        self.pos_edit.setPlainText(pos)
        self.neg_edit.setPlainText(neg)
        self._chat_add("Assistant",
                       f"<i>{spec.description}</i><br>Build: {spec.build}<br>Outfit: {spec.outfit}"
                       + (f"<br>Hair: {spec.hair_color}" if spec.hair_color else "")
                       + "<br><br>The prompts are updated. Press <b>Generate 3D model</b> when ready, or ask for changes.")
        self._refresh_llm_status()
        self._pump_chat()

    def _chat_err(self, msg: str) -> None:
        self.chat_busy = False
        inflight, self._inflight = self._inflight, None
        if is_unavailable(msg) and inflight is not None and inflight[1] < 1:
            # The server is not answering (still loading, or it stopped): restart it and retry the message once.
            self.llm_state = "starting"
            self._told_waiting = True
            self._update_service_label()
            self._refresh_llm_status()
            self._chat_add("Assistant", "<i>I lost my connection. Restarting, then I will answer.</i>")
            self.chat_queue.insert(0, inflight[0])
            self._run_async(self._start_llm, self._llm_ready, self._llm_failed)
            return
        self._chat_add("Assistant", f"<span style='color:{ERR}'>{msg}</span>")
        self._refresh_llm_status()
        self._pump_chat()

    # -- generate -------------------------------------------------------------
    def _reset_example(self) -> None:
        pos, neg = example_prompts(self.cfg.prompt_style, self.canvas)
        self.pos_edit.setPlainText(pos)
        self.neg_edit.setPlainText(neg)
        self.spec = None

    def _generate(self) -> None:
        pos, neg = self.pos_edit.toPlainText().strip(), self.neg_edit.toPlainText().strip()
        if not pos:
            QMessageBox.information(self, APP_TITLE, "The positive prompt is empty.")
            return
        seed_text = self.seed_edit.text().strip()
        try:
            seed = int(seed_text) if seed_text else None
        except ValueError:
            QMessageBox.information(self, APP_TITLE, "The seed must be a whole number, or left empty for random.")
            return
        workflow = json.loads(self.cfg.workflow_path.read_text(encoding="utf-8"))
        self.cancel.clear()
        self.generating = True
        self.gen_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.preview_stack.setCurrentIndex(1)
        self.bar.setRange(0, 0)
        self.stage_label.setText("Starting...")
        self.detail_label.setText("")
        self.idle_label.setVisible(False)
        self.checklist.setText("")
        self.result_label.setText("")
        for b in (self.open_model, self.open_sheet):
            b.setEnabled(False)
        for rb in self.res_buttons.values():
            rb.setEnabled(False)
        size = self.canvas

        def job() -> RunResult:
            return run_pipeline(
                self.cfg.comfy_url, workflow, pos, neg, self.cfg.comfy_dir / "output", seed, self.cancel,
                lambda snap: self.progress_signal.emit(snap), resolution=size,
            )

        self._run_async(job, self._gen_ok, self._gen_err)

    def _on_progress(self, snap: Snapshot) -> None:
        if snap.fraction is None:
            self.bar.setRange(0, 0)  # no live progress available: busy indicator
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(snap.fraction * 1000))
        self.stage_label.setText(snap.headline)
        self.detail_label.setText(snap.detail)
        self.idle_label.setText(snap.note)
        self.idle_label.setVisible(bool(snap.note))
        marks = {"done": ("&#10003;", OK), "active": ("&#9679;", ACCENT), "pending": ("&#9675;", FAINT)}
        lines = []
        for label, state in snap.stages:
            mark, color = marks[state]
            text_color = TEXT if state == "active" else MUTED
            weight = "600" if state == "active" else "400"
            lines.append(f"<span style='color:{color}'>{mark}</span>&nbsp;&nbsp;<span style='color:{text_color}; font-weight:{weight}'>{label}</span>")
        self.checklist.setText("<br>".join(lines))

    def _cancel(self) -> None:
        self.cancel.set()
        self.cancel_btn.setEnabled(False)

    def _gen_done(self) -> None:
        self.generating = False
        for key, rb in self.res_buttons.items():
            rb.setEnabled(self.res_options[key].enabled)
        self.bar.setRange(0, 1000)
        self.preview_stack.setCurrentIndex(0)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(True)
        self.gen_btn.setEnabled(self.ready)
        self.statusBar().clearMessage()

    def _gen_ok(self, result: RunResult) -> None:
        self.last = result
        self._gen_done()
        if result.image_files:
            self.image_view.set_image(QPixmap(str(result.image_files[0])))
        seeds = ", ".join(f"{v}" for v in result.seeds.values())
        self.result_label.setText(f"<span style='color:{OK}'><b>Done.</b></span> Saved to {html.escape(str(result.glb_files[0]))}<br>"
                                  f"<span style='color:{MUTED}'>Seeds used: {seeds}</span>")
        self.open_model.setEnabled(True)
        self.open_sheet.setEnabled(bool(result.image_files))
        self._load_model(result.glb_files[0])

    def _load_model(self, path: Path) -> None:
        self.model_note.setText("Loading 3D preview...")
        self.model_stack.setCurrentWidget(self.model_note)
        self._run_async(lambda: load_glb(path), self._model_loaded, self._model_failed)

    def _model_loaded(self, mesh: Any) -> None:
        if self.model_view is None:
            self.model_view = ModelView()  # created on first use so the GL context is only needed once there is a model
            self.model_view.failed.connect(self._model_failed)
            self.model_stack.addWidget(self.model_view)
        self.model_view.set_mesh(mesh)
        self.model_stack.setCurrentWidget(self.model_view)

    def _model_failed(self, msg: str) -> None:
        self.model_note.setText(f"The 3D preview is not available: {msg}")
        self.model_stack.setCurrentWidget(self.model_note)

    def _gen_err(self, msg: str) -> None:
        self._gen_done()
        self.result_label.setText(f"<span style='color:{ERR}'><b>Could not finish:</b></span> {html.escape(msg)}")

    # -- updates / close ------------------------------------------------------
    def _check_updates(self) -> None:
        url = Manifest.load().data.get("update_url", "")
        try:
            report = check_for_updates(self.cfg, url)
        except Exception as exc:
            QMessageBox.warning(self, APP_TITLE, f"Could not check for updates: {exc}")
            return
        if report is None:
            QMessageBox.information(self, APP_TITLE, "No update channel is configured for this build.")
        elif not report.available:
            QMessageBox.information(self, APP_TITLE, "You are up to date.")
        else:
            QMessageBox.information(self, APP_TITLE, "Updates are available:\n\n" + "\n".join(report.changes) +
                                    "\n\nDownload the newer setup program and run it on the same install folder.")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self.gen_btn.isEnabled() and self.cancel_btn.isVisible():
            if QMessageBox.question(self, APP_TITLE, "A model is still being generated. Quit anyway?") != QMessageBox.Yes:
                event.ignore()
                return
            self.cancel.set()
        self.services.stop_all()
        event.accept()


def run_app(cfg: InstallConfig) -> int:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    win = MainWindow(cfg)
    win.show()
    apply_window_chrome(win)
    return app.exec()
