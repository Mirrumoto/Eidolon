"""The desktop app shown after installation: chat (optional), prompt editor, generate."""
from __future__ import annotations

import html
import json
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider,
    QSplitter, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import __version__
from ..compat import Availability
from ..config import InstallConfig
from ..hardware import detect_hardware
from ..manifest import Manifest
from ..runtime.glb import load_glb
from ..runtime.llm import LlmClient, LlmError, is_server_error, is_unavailable
from ..runtime.orchestrator import Cancelled, PipelineError, RunResult, run_pipeline, vram_stats
from ..runtime.prompts import (
    EXAMPLE_SPEC, PROMPT_RULES, RESOLUTIONS, CharacterSpec, PoseParams, build_prompts, compose_positive,
    default_rule_state, example_prompts, example_subject, find_conflicts, subject_from_spec,
)
from ..runtime.progress import Snapshot
from ..runtime.outputs import RunGroup, classify, scan_runs
from ..runtime.services import ServiceManager
from ..runtime.skeleton import KIBBE, POSE_PRESETS, Skeleton, SkeletonError, frame_params, measurements, write_wireframe
from ..updates import check_for_updates
from ..vram import best_resolution, resolution_options
from .model_dialog import ModelDialog
from .model_view import ModelView
from .skeleton_editor import SkeletonEditor
from .styles import ACCENT, DISABLED, ELEV, ERR, FAINT, MUTED, OK, TEXT, WARN_SOFT, apply_theme, apply_window_chrome, repolish
from .widgets import BrandGlyph, ClickableCard, ImageView, ResettableSlider, VramPill, make_disclosure

APP_TITLE = "Eidolon"
RESOLUTION_NAME = {"standard": "Standard", "large": "Large"}
RESOLUTION_TEXT = {
    "standard": "Faster, uses less video memory.",
    "large": "More detail, needs more video memory.",
}
STATE_COLOR = {"ready": OK, "generating": ACCENT, "starting": ACCENT, "failed": ERR, "off": MUTED}

# Taller than 1.05 would run off the 1024 px wireframe canvas, which generate_openpose_3view.py rejects.
HEIGHT_RANGE = (0.75, 1.05)
HEAD_RANGE = (4.0, 9.0)
HEAD_STEPS_PER_UNIT = 2  # the head count slider moves in half heads
HEAD_PRESETS = (("Compact", 6.5), ("Realistic", 7.5), ("Heroic", 8.5))
MULTIPLIER_RANGE = (0.85, 1.30)
WIRE_SIZES = (("large", "1536 \u00d7 1024 (default)"), ("standard", "1152 \u00d7 768"))  # same " w × h " format as the sheet size buttons
MERGE_BACKENDS = (("Auto (Blender if found)", False), ("Pure Python", True))
INSPECTOR_TABS = (("concept", "Concept"), ("body", "Body & Rig"), ("pipeline", "Pipeline"))
# The preview viewport's tabs; stack order must match (sheet, cut-outs, skeleton editor, 3D model).
PREVIEW_TABS = (("skeleton", "Skeleton"), ("sheet", "Character sheet"), ("cutouts", "Cutouts"), ("model", "3D"))
# The 3D tab's viewport controls: shading looks (model_view.SHADING_MODES) and the mesh switch shown
# only when a run saved more than one GLB (raw body, merged head+body, standalone head pass).
MODEL_SHADING = (("lit", "Lit"), ("clay", "Clay"), ("wireframe", "Wireframe"))
MODEL_VARIANTS = (("raw", "Raw"), ("merged", "Merged"), ("head", "Head"))
PROPORTION_DEFAULTS = {"height_scale": 1.0, "head_count": 7.5, "head_scale_multiplier": 1.15}
JOINT_READOUT_HINT = "Hover a handle to see its values; drag to reshape."
HISTORY_LIMIT = 12  # most recent output runs the filmstrip shows (bounded lazy load)
THUMB_SIZE = (116, 84)  # filmstrip thumbnail box; cards are a fixed width so the strip never reflows
VRAM_POLL_MS = 2500  # gentle /system_stats heartbeat for the header VRAM pill; off the UI thread, never blocking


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


class _PreviewStack(QStackedWidget):
    """The viewport stack with drag-and-drop enabled: dropped file URLs are handed to the window as paths."""

    files_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt API)
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)


class MainWindow(QMainWindow):
    status_text = Signal(str)
    progress_signal = Signal(object)
    files_signal = Signal(object)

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
        # Live-preview state: what the current (or a selected history) run has shown so far. Cleared
        # at the start of every run so no image from an earlier run can linger in the viewport.
        self.live_sheet: Optional[Path] = None
        self.cutout_files: dict[str, Path] = {}
        self.preview_run: Optional[RunGroup] = None  # a filmstrip-selected history run, when clicked
        # The meshes the 3D tab can switch between for the active run (Raw / Merged / Head) and which
        # one the viewport currently shows; rebuilt by _set_model_variants on every new selection.
        self._model_variants: dict[str, Path] = {}
        self._model_variant_current: Optional[str] = None
        self.history_runs: list[RunGroup] = []
        self._history_cards: list[ClickableCard] = []
        self._sheet_shown = False  # the finished sheet takes over the viewport once per run
        self.shown_style = cfg.prompt_style
        self.manifest = Manifest.load()
        self.gpu_total_gb = self._gpu_total()
        self.res_options = self._resolution_options()
        stored = self._stored_proportions()
        saved = stored["resolution"]
        self.resolution_key = saved if saved in self.res_options and self.res_options[saved].enabled else best_resolution(self.res_options)
        self.skeleton = stored["skeleton"] or Skeleton.from_params(
            PoseParams(height_scale=stored["height_scale"], head_count=stored["head_count"]))
        self.skeleton_view = SkeletonEditor(self.skeleton)
        self.skeleton_view.symmetry = stored["symmetry"]
        self.skeleton_view.hovered.connect(self._skeleton_hover)
        self.llm_state = "starting" if self.llm else "off"  # starting | ready | failed
        self.comfy_state = "starting"
        # Subject / rule split: the prompt sent for a run is composed from the Subject edit plus the
        # enabled boilerplate rules. Rule state is session-only (never written to install.json).
        self.rule_state = default_rule_state()
        self._hair_color = EXAMPLE_SPEC["hair_color"]  # colours the hair rule until a spec or a hand edit says otherwise
        self._seeding_subject = False  # True while code (not the user) rewrites the Subject edit
        self.chat_queue: list[tuple[str, int]] = []  # queued messages as (text, attempts) so the retry-once cap survives restarts
        self.chat_busy = False
        self._inflight: Optional[tuple[str, int]] = None
        self._told_waiting = False
        # While the assistant is in a chat-failed state, poll /health in the background so the status dot
        # clears by itself once the server answers again (never while a run is in flight).
        self._llm_recheck = QTimer(self)
        self._llm_recheck.setInterval(15000)
        self._llm_recheck.timeout.connect(self._recheck_llm)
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
        # Studio layout: the Inspector card and the Preview card float on the window base with a little air around them.
        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(12, 12, 12, 12)
        cl.setSpacing(0)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(10)  # the air between the two cards; still a grabbable divider
        split.addWidget(self._inspector_panel())
        split.addWidget(self._preview_panel())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 908])
        cl.addWidget(split, 1)
        col.addWidget(content, 1)
        self.statusBar().setSizeGripEnabled(False)
        self.status_text.connect(self._set_status)
        self.progress_signal.connect(self._on_progress)
        self.files_signal.connect(self._on_run_files)

        self._update_service_label()
        self._run_async(self._start_comfy, self._comfy_ready, self._comfy_failed)
        if self.llm:  # start the assistant right away, in parallel with the image engine
            self._run_async(self._start_llm, self._llm_ready, self._llm_failed)
        # Gentle /system_stats heartbeat for the header VRAM pill. Each read runs off the UI thread;
        # until ComfyUI answers (or if it never does) the pill sits in its subtle "VRAM: —" state.
        self._vram_inflight = False
        self._vram_timer = QTimer(self)
        self._vram_timer.setInterval(VRAM_POLL_MS)
        self._vram_timer.timeout.connect(self._poll_vram)
        self._vram_timer.start()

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
        row.addWidget(BrandGlyph())
        brand = QLabel(APP_TITLE)
        brand.setObjectName("brand")
        self.svc_label = QLabel("")
        self.svc_label.setTextFormat(Qt.RichText)
        self.svc_label.setObjectName("muted")
        # Reserved width for the longest state pair ("Image engine: generating  Assistant: starting"):
        # swapping states must not shove the model button and menu sideways.
        self.svc_label.setMinimumWidth(310)
        # Fixed-width telemetry pill: live VRAM updates can never reflow the header row.
        self.vram_pill = VramPill()
        self.model_btn = QPushButton(self._model_button_text())
        self.model_btn.setObjectName("ghost")
        self.model_btn.setToolTip(self._model_button_tooltip())
        self.model_btn.clicked.connect(self._open_models)
        more = QPushButton("•••")
        more.setObjectName("ghost")
        more.setToolTip("Folders, updates and about")
        more.setMenu(self._build_menu(more))
        row.addWidget(brand)
        row.addStretch(1)
        row.addWidget(self.vram_pill)
        row.addSpacing(8)
        row.addWidget(self.svc_label)
        row.addSpacing(8)
        row.addWidget(self.model_btn)
        row.addWidget(more)
        return bar

    def _model_label(self) -> str:
        return self.manifest.image_models[self.cfg.image_model]["variants"][self.cfg.variant]["label"]

    def _model_button_text(self) -> str:
        return f"Model: {self._model_label()}  \u25be"

    def _model_button_tooltip(self) -> str:
        """Concise cues for the active model, strictly from fields present in data/manifest.json."""
        model = self.manifest.image_models[self.cfg.image_model]
        lines = [f"{model['title']} \u2014 {model['tagline']}",
                 "Click to install other image models and switch between them."]
        vram = []
        if model.get("min_total_vram_gb"):
            vram.append(f"{model['min_total_vram_gb']:g} GB minimum")
        if model.get("recommended_vram_gb"):
            vram.append(f"{model['recommended_vram_gb']:g} GB recommended")
        if vram:
            lines.insert(1, "VRAM: " + " \u00b7 ".join(vram))
        return "\n".join(lines)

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

    def _inspector_panel(self) -> QWidget:
        """The left card: everything you set up, in three tabs, with Generate pinned below all of them."""
        w = QFrame()
        w.setObjectName("card")  # elevated surface tier: a faint-bordered card floating on the window base
        w.setMinimumWidth(360)
        outer = QVBoxLayout(w)
        outer.setContentsMargins(20, 16, 20, 14)
        outer.setSpacing(10)

        # Built in dependency order: the proportions and the wire combo exist before the sheet size buttons
        # are checked (that fires _resolution_changed, which syncs both prompts and the combo).
        prop_section = self._proportions_section()
        # Created before the sheet size buttons are checked, but placed in the Pipeline tab's Advanced
        # disclosure: it auto-follows the Sheet size choice and only overrides it when changed directly.
        self.wire_combo = QComboBox()
        for key, label in WIRE_SIZES:
            self.wire_combo.addItem(label, key)
        self.wire_combo.setToolTip("The wireframe strip is always the size of the sheet it guides; changing this changes the sheet size.")
        self.wire_combo.currentIndexChanged.connect(self._wire_combo_changed)  # connected last: it drives the sheet size buttons
        concept = self._concept_page()  # checks the saved sheet size and refreshes the wire options

        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.inspector_tab = "concept"
        self.inspector_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for key, text in INSPECTOR_TABS:
            btn = QPushButton(text)
            btn.setObjectName("seg")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            group.addButton(btn)
            self.inspector_buttons[key] = btn
            tabs.addWidget(btn, 1)
        outer.addLayout(tabs)

        # Every page stays alive in the stack, so widget state survives tab switches.
        self.inspector_stack = QStackedWidget()
        self.inspector_stack.addWidget(self._scroll_page(concept))
        self.inspector_stack.addWidget(self._scroll_page(self._body_page(prop_section)))
        self.inspector_stack.addWidget(self._scroll_page(self._pipeline_page()))
        for key, btn in self.inspector_buttons.items():
            btn.toggled.connect(lambda on, k=key: on and self._show_inspector_tab(k))
        outer.addWidget(self.inspector_stack, 1)

        # Pinned action bar: Generate is one click away from every tab.
        bar = QFrame()
        bar.setObjectName("footer")
        brow = QHBoxLayout(bar)
        brow.setContentsMargins(0, 10, 0, 0)
        brow.setSpacing(8)
        self.gen_btn = QPushButton("Generate 3D model")
        self.gen_btn.setObjectName("primary")  # the only solid primary button in the app
        self.gen_btn.setEnabled(False)
        self.gen_btn.clicked.connect(self._generate)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel)
        brow.addWidget(self.gen_btn, 1)
        brow.addWidget(self.cancel_btn)
        outer.addWidget(bar)

        self.inspector_buttons[self.inspector_tab].setChecked(True)
        return w

    @staticmethod
    def _scroll_page(body: QWidget) -> QWidget:
        """One tab page in a scroll area, so a tall form never clips on a small window."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        return scroll

    def _show_inspector_tab(self, key: str) -> None:
        self.inspector_tab = key
        self.inspector_stack.setCurrentIndex(next(i for i, (k, _) in enumerate(INSPECTOR_TABS) if k == key))

    def _concept_page(self) -> QWidget:
        """The assistant (when installed), both prompts and the sheet size choice — everything about *what* to draw."""
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(8)
        if self.llm:
            chat_body = QWidget()
            cl = QVBoxLayout(chat_body)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(6)
            self.llm_status = QLabel("")
            self.llm_status.setWordWrap(True)
            self.chat = QTextBrowser()
            self.chat.setObjectName("flat")
            self.chat.setOpenLinks(False)
            self.chat.setMinimumHeight(150)  # a compact log: the tab is about prompts first, chat second
            # Capped so appended messages scroll inside the box instead of growing the tab page and
            # toggling its scrollbar (which rewraps everything below: the visible jitter).
            self.chat.setMaximumHeight(220)
            self.chat.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.chat_input = QLineEdit()
            self.chat_input.setPlaceholderText("Describe a character or request edits...")
            self.chat_input.returnPressed.connect(self._send_chat)
            self.chat_input.textChanged.connect(self._refresh_send_btn)
            self.send_btn = QPushButton("Send")
            self.send_btn.setObjectName("secondary")  # accent outline: Generate stays the only solid primary button
            self.send_btn.clicked.connect(self._send_chat)
            self._refresh_send_btn()  # starts disabled: the input is empty until the user types
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addWidget(self.chat_input, 1)
            row.addWidget(self.send_btn)
            cl.addWidget(self.llm_status)
            cl.addWidget(self.chat, 1)
            cl.addLayout(row)
            lay.addWidget(make_disclosure("Assistant", chat_body, checked=True))
            lay.addWidget(chat_body)
        else:
            hint = QLabel("An example is loaded. Change the character details, then press Generate. "
                          "The parts that control the three-view layout are already included.")
            hint.setObjectName("muted")
            hint.setWordWrap(True)
            lay.addWidget(hint)
        lay.addSpacing(4)
        lay.addWidget(self._caption("Subject"))
        # The Subject holds the character only; the turnaround boilerplate lives in the rule chips below
        # and is composed into the prompt at Generate time. Capped height + internal scroll: a long
        # description never pushes the rest of the tab around.
        self.pos_edit = QPlainTextEdit()
        self.pos_edit.setMinimumHeight(120)
        self.pos_edit.setMaximumHeight(180)
        lay.addWidget(self.pos_edit)
        self.pos_edit.textChanged.connect(self._subject_edited)

        # Sheet & style rules: collapsed by default so the tab stays tight beside the 150 px chat log.
        rules_body = self.rules_body = QWidget()
        rl = QVBoxLayout(rules_body)
        rl.setContentsMargins(0, 2, 0, 0)
        rl.setSpacing(6)
        self.rule_chips: dict[str, QPushButton] = {}
        for rule in PROMPT_RULES:
            chip = QPushButton(rule.label)
            chip.setObjectName("seg")
            chip.setCheckable(True)
            chip.setChecked(self.rule_state[rule.key])
            chip.setToolTip(rule.hint)
            chip.setCursor(Qt.PointingHandCursor)
            chip.toggled.connect(lambda on, k=rule.key: self._rule_toggled(k, on))
            self.rule_chips[rule.key] = chip
            rl.addWidget(chip)
        lay.addWidget(make_disclosure("Sheet & style rules", rules_body))
        lay.addWidget(rules_body)

        self.conflict_note = QLabel("")
        self.conflict_note.setTextFormat(Qt.RichText)
        self.conflict_note.setWordWrap(True)
        self.conflict_note.setVisible(False)
        lay.addWidget(self.conflict_note)

        lay.addWidget(self._caption("What to avoid"))
        # Created before the sheet size buttons below: toggling a size rewrites the frame size in both prompts.
        self.neg_edit = QPlainTextEdit()
        self.neg_edit.setMinimumHeight(90)
        self.neg_edit.setMaximumHeight(130)
        lay.addWidget(self.neg_edit)
        self.neg_note = QLabel("Z-Image-Turbo ignores the negative prompt. Put everything you want in the positive prompt.")
        self.neg_note.setObjectName("warn")
        self.neg_note.setWordWrap(True)
        self.neg_note.setVisible(self.cfg.image_model == "zimage")
        lay.addWidget(self.neg_note)
        self._seed_prompts(None)  # example subject + baseline negative; rules keep their default state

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
        self.res_buttons[self.resolution_key].setChecked(True)  # fires _resolution_changed: prompts and wire combo follow
        self._refresh_wire_options()
        if self.llm:
            self._refresh_llm_status()
            self._chat_add("Assistant", "Hi! Describe the character you want and I will write the prompts. "
                                        "Then ask for changes, like \"make her older\" or \"give her a red jacket\".")
        return body

    def _body_page(self, prop_section: QWidget) -> QWidget:
        """The rigging tab: the skeleton controls and their presets."""
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.addWidget(prop_section)
        lay.addStretch(1)
        return body

    def _pipeline_page(self) -> QWidget:
        """The run options: the head-merge pass and the few overrides most runs never touch."""
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(8)
        disclosure, self.merge_box = self._head_merge_section()
        lay.addWidget(disclosure)
        lay.addWidget(self.merge_box)

        adv = QWidget()
        al = QVBoxLayout(adv)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(8)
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
        al.addWidget(self._caption("Wireframe resolution"))
        al.addWidget(self.wire_combo)
        lay.addWidget(make_disclosure("Advanced", adv))
        lay.addWidget(adv)
        lay.addStretch(1)
        return body

    def _head_merge_section(self) -> tuple[QPushButton, QWidget]:
        """The head-merge disclosure and its content, built from the saved settings."""
        stored = self._stored_proportions()
        adv = QWidget()
        al = QVBoxLayout(adv)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(8)
        self.merge_check = QCheckBox("Merge a high-detail head onto the body")
        self.merge_check.setToolTip("Runs a second, high-detail head pass and grafts it onto the body mesh. Takes longer.")
        self.merge_check.setChecked(stored["merge_head"])
        al.addWidget(self.merge_check)
        self.mult_caption = self._caption("Head scale multiplier")
        self.mult_slider = QSlider(Qt.Horizontal)
        self.mult_slider.setRange(round(MULTIPLIER_RANGE[0] * 100), round(MULTIPLIER_RANGE[1] * 100))
        self.mult_slider.setValue(round(stored["head_scale_multiplier"] * 100))
        self.mult_label = QLabel("")
        self.mult_label.setFixedWidth(72)
        self.mult_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.mult_slider.valueChanged.connect(self._mult_changed)
        self._mult_changed()
        al.addWidget(self.mult_caption)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.mult_slider, 1)
        row.addWidget(self.mult_label)
        al.addLayout(row)
        self.backend_caption = self._caption("Merge backend")
        self.backend_combo = QComboBox()
        for label, force_python in MERGE_BACKENDS:
            self.backend_combo.addItem(label, force_python)
        self.backend_combo.setCurrentIndex(1 if stored["force_python_merge"] else 0)
        al.addWidget(self.backend_caption)
        al.addWidget(self.backend_combo)
        self.merge_check.toggled.connect(self._merge_toggled)
        self._merge_toggled(self.merge_check.isChecked())
        return make_disclosure("Head merge (advanced)", adv), adv

    def _preview_panel(self) -> QWidget:
        w = QFrame()
        w.setObjectName("card")  # the second elevated card; the stages inside read as recessed viewports
        lay = QVBoxLayout(w)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(12)
        title = QLabel("Preview")
        title.setObjectName("heading")
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(title)
        head.addStretch(1)
        self.preview_tab = "skeleton"
        self.tab_buttons: dict[str, QPushButton] = {}
        tab_group = QButtonGroup(self)
        for key, text in PREVIEW_TABS:
            tab = QPushButton(text)
            tab.setObjectName("seg")
            tab.setCheckable(True)
            tab.setCursor(Qt.PointingHandCursor)
            tab_group.addButton(tab)
            self.tab_buttons[key] = tab
            head.addWidget(tab)
        lay.addLayout(head)

        stage = QFrame()
        stage.setObjectName("stage")
        sl = QVBoxLayout(stage)
        sl.setContentsMargins(4, 4, 4, 4)
        self.preview_stack = _PreviewStack()  # accepts dropped .png / .glb files (see _drop_files)
        self.preview_stack.files_dropped.connect(self._drop_files)
        self.image_view = ImageView("No preview yet", "Your character sheet will appear here once it is generated.")
        self.image_view.clicked.connect(self._open_current_sheet)
        self.preview_stack.addWidget(self.image_view)  # 0: Character sheet
        self.preview_stack.addWidget(self._cutouts_page())  # 1: Cut-outs, filled in live during the 2D pass
        self.preview_stack.addWidget(self._skeleton_page())  # 2: Skeleton
        self.model_page = self._model_page()  # 3: the 3D model, a first-class tab beside the others
        self.preview_stack.addWidget(self.model_page)
        sl.addWidget(self.preview_stack)
        for key, tab in self.tab_buttons.items():
            tab.toggled.connect(lambda on, k=key: on and self._show_preview_tab(k))
        lay.addWidget(stage, 3)

        # The progress HUD docks under the viewport: a run no longer blanks the canvas, the sheet /
        # cut-outs / skeleton stay visible while the stage, bar and ticking numbers update below.
        self.hud = self._progress_hud()
        lay.addWidget(self.hud)

        lay.addWidget(self._history_strip())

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
        self.open_model.clicked.connect(self._open_current_model)
        self.open_sheet.clicked.connect(self._open_current_sheet)
        self.open_folder.clicked.connect(lambda: self._open_path(self.cfg.comfy_dir / "output"))
        self.open_folder.setEnabled(True)
        lay.addLayout(orow)
        self.tab_buttons[self.preview_tab].setChecked(True)
        return w

    def _cutouts_page(self) -> QWidget:
        """Front / left / back cut-outs side by side, filled in as the running job saves them."""
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.cutout_views: dict[str, ImageView] = {}
        for view in ("front", "left", "back"):
            iv = ImageView(f"{view.capitalize()} view", "The split views appear here as soon as the 2D pass saves them.")
            iv.setMinimumSize(150, 150)  # three side by side must fit the panel beside the inspector
            iv.clicked.connect(lambda v=view: self._open_cutout(v))
            self.cutout_views[view] = iv
            lay.addWidget(iv, 1)
        return page

    def _open_cutout(self, view: str) -> None:
        path = self.cutout_files.get(view)
        if path is not None and path.is_file():
            self._open_path(path)

    def _model_page(self) -> QWidget:
        """The 3D tab: a compact control bar (camera reset, turntable, shading, mesh switch) docked
        above the spinning-model stage. The controls stay out of the viewport itself; "Open 3D model"
        and "Output folder" remain in the card's footer row."""
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.model_reset_btn = QPushButton("Reset camera")
        self.model_reset_btn.setObjectName("seg")
        self.model_reset_btn.setCursor(Qt.PointingHandCursor)
        self.model_reset_btn.setToolTip("Return to the default angle (double-clicking the viewport does the same)")
        self.model_reset_btn.clicked.connect(self._reset_model_camera)
        bar.addWidget(self.model_reset_btn)

        self.turntable_btn = QPushButton("Turntable")
        self.turntable_btn.setObjectName("seg")
        self.turntable_btn.setCheckable(True)
        self.turntable_btn.setChecked(True)  # the spin is on by default, exactly as it always was
        self.turntable_btn.setCursor(Qt.PointingHandCursor)
        self.turntable_btn.setToolTip("Slowly spin the model while this tab is visible")
        self.turntable_btn.toggled.connect(self._turntable_toggled)
        bar.addWidget(self.turntable_btn)

        bar.addSpacing(10)
        shade_label = QLabel("Shading")
        shade_label.setObjectName("caption")
        bar.addWidget(shade_label)
        self.shading_buttons: dict[str, QPushButton] = {}
        shade_group = QButtonGroup(self)  # exclusive: one look at a time
        for key, text in MODEL_SHADING:
            btn = QPushButton(text)
            btn.setObjectName("seg")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            shade_group.addButton(btn)
            self.shading_buttons[key] = btn
            bar.addWidget(btn)
        self.shading_buttons["lit"].setChecked(True)
        for key, btn in self.shading_buttons.items():
            btn.toggled.connect(lambda on, k=key: on and self._set_shading(k))

        # Raw / Merged / Head: hidden until the active run actually saved more than one mesh.
        self.model_variant_buttons: dict[str, QPushButton] = {}
        variant_group = QButtonGroup(self)  # exclusive: one mesh shown at a time
        for key, text in MODEL_VARIANTS:
            btn = QPushButton(text)
            btn.setObjectName("seg")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"Show the {text.lower()} GLB of this run")
            btn.setVisible(False)
            variant_group.addButton(btn)
            self.model_variant_buttons[key] = btn
            bar.addWidget(btn)
        for key, btn in self.model_variant_buttons.items():
            btn.toggled.connect(lambda on, k=key: on and self._switch_model_variant(k))

        bar.addStretch(1)
        lay.addLayout(bar)

        self.model_caption = self._caption("3D model  \u00b7  drag to turn, scroll to zoom, double-click to reset")
        lay.addWidget(self.model_caption)

        self.model_stage = QFrame()
        self.model_stage.setObjectName("stage")
        self.model_stage.setMinimumHeight(220)
        ml = QVBoxLayout(self.model_stage)
        ml.setContentsMargins(4, 4, 4, 4)
        self.model_stack = QStackedWidget()
        self.model_note = QLabel("The 3D model will spin here once it is generated.")
        self.model_note.setObjectName("muted")
        self.model_note.setAlignment(Qt.AlignCenter)
        self.model_note.setWordWrap(True)
        self.model_stack.addWidget(self.model_note)
        ml.addWidget(self.model_stack)
        lay.addWidget(self.model_stage, 1)
        return page

    # -- 3D tab controls ----------------------------------------------------------
    def _reset_model_camera(self) -> None:
        if self.model_view is not None:
            self.model_view.reset_camera()

    def _turntable_toggled(self, on: bool) -> None:
        if self.model_view is not None:
            self.model_view.set_spinning(on)

    def _set_shading(self, key: str) -> None:
        if self.model_view is not None:
            self.model_view.set_shading(key)

    def _ordered_variants(self, found: dict[str, Path]) -> dict[str, Path]:
        """The variant map in button order (Raw, Merged, Head), keeping only meshes that exist."""
        return {key: found[key] for key, _ in MODEL_VARIANTS if key in found}

    @staticmethod
    def _primary_variant(variants: dict[str, Path]) -> Optional[str]:
        """The variant a fresh load shows: merged first (matching _primary_glb), then raw, then head."""
        for key in ("merged", "raw", "head"):
            if key in variants:
                return key
        return None

    def _set_model_variants(self, variants: dict[str, Path], current: Optional[str]) -> None:
        """Point the Raw / Merged / Head switch at one run's meshes; hide it entirely when there is
        only a single mesh (or none), so the bar never offers a choice that does not exist."""
        self._model_variants = variants
        self._model_variant_current = current
        multi = len(variants) > 1
        for key, btn in self.model_variant_buttons.items():
            visible = multi and key in variants
            btn.setVisible(visible)
            if visible and key == current:
                btn.setChecked(True)  # the guard in _switch_model_variant keeps this from reloading

    def _switch_model_variant(self, key: str) -> None:
        path = self._model_variants.get(key)
        if path is None or key == self._model_variant_current:
            return  # re-clicking the shown mesh must not reload it
        self._model_variant_current = key
        self._load_model(path)

    def _variants_for_result(self, result: RunResult) -> dict[str, Path]:
        found = {}
        if result.glb_files:
            found["raw"] = result.glb_files[0]
        if result.merged_glb_files:
            found["merged"] = result.merged_glb_files[0]
        if result.head_glb_files:
            found["head"] = result.head_glb_files[0]
        return self._ordered_variants(found)

    def _variants_for_group(self, group: RunGroup) -> dict[str, Path]:
        kinds = {"body_glb": "raw", "merged_glb": "merged", "head_glb": "head"}
        found = {}
        for path in group.files:
            key = kinds.get(classify(path))
            if key is not None and key not in found and path.is_file():
                found[key] = path
        return self._ordered_variants(found)

    # -- runs / history filmstrip ------------------------------------------------
    def _history_strip(self) -> QWidget:
        """A slim, collapsed-by-default strip under the viewport: recent output runs as thumbnail
        cards. The folder scan runs off the UI thread and is capped at HISTORY_LIMIT runs."""
        strip = QFrame()
        strip.setObjectName("strip")
        lay = QVBoxLayout(strip)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.strip_toggle = QPushButton("\u25b8  Runs")
        self.strip_toggle.setObjectName("disclosure")
        self.strip_toggle.setCheckable(True)
        self.strip_toggle.setCursor(Qt.PointingHandCursor)
        self.strip_toggle.setToolTip("Recent generations found in the output folder")
        self.strip_count = QLabel("")
        self.strip_count.setObjectName("caption")
        self.strip_toggle.toggled.connect(self._strip_toggled)
        top.addWidget(self.strip_toggle)
        top.addWidget(self.strip_count)
        top.addStretch(1)
        lay.addLayout(top)

        self.strip_body = QWidget()
        self.strip_body.setVisible(False)  # compact by default: it must not crowd the canvas
        bl = QVBoxLayout(self.strip_body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        self.strip_scroll = QScrollArea()
        self.strip_scroll.setWidgetResizable(False)
        self.strip_scroll.setFrameShape(QFrame.NoFrame)
        self.strip_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.strip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.strip_scroll.setMaximumHeight(THUMB_SIZE[1] + 62)  # one row of cards, never taller
        self.strip_row = QWidget()
        self.strip_layout = QHBoxLayout(self.strip_row)
        self.strip_layout.setContentsMargins(0, 0, 4, 0)
        self.strip_layout.setSpacing(8)
        self.strip_scroll.setWidget(self.strip_row)
        bl.addWidget(self.strip_scroll)
        lay.addWidget(self.strip_body)
        return strip

    def _strip_toggled(self, on: bool) -> None:
        self.strip_toggle.setText("\u25be  Runs" if on else "\u25b8  Runs")
        self.strip_body.setVisible(on)
        if on:
            self._scan_history()  # bounded lazy load: only an expanded strip pays for the scan

    def _scan_history(self) -> None:
        """Scan <comfy_dir>/output off the UI thread; results arrive via _history_scanned."""
        self._run_async(lambda: scan_runs(self.cfg.comfy_dir / "output", limit=HISTORY_LIMIT),
                        self._history_scanned, lambda _msg: None)

    def _history_scanned(self, groups: list) -> None:
        for card in self._history_cards:  # rebuild the row from scratch; stale cards go with it
            card.hide()
            card.setParent(None)
            card.deleteLater()
        self._history_cards = []
        self.history_runs = list(groups)
        self.strip_count.setText(f"{len(groups)} recent" if groups else "No outputs yet")
        for group in groups:
            card = self._history_card(group)
            self._history_cards.append(card)
            self.strip_layout.addWidget(card)

    def _history_card(self, group: RunGroup) -> ClickableCard:
        card = ClickableCard()
        card.setObjectName("thumb")
        card.setProperty("clickable", True)
        card.setCursor(Qt.PointingHandCursor)
        card.setFixedWidth(THUMB_SIZE[0] + 16)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        thumb = QLabel()
        thumb.setAlignment(Qt.AlignCenter)
        thumb.setFixedSize(*THUMB_SIZE)
        pix = self._thumb_pixmap(group)
        if pix is not None:
            thumb.setPixmap(pix)
        else:  # a run with only meshes: no picture to show, the badges say what it is
            thumb.setText("3D model" if group.glb else "No preview")
            thumb.setObjectName("caption")
        lay.addWidget(thumb)

        stamp = time.strftime("%m-%d %H:%M", time.localtime(group.newest_mtime())) if group.newest_mtime() else ""
        caption = QLabel(f"{stamp}  \u00b7  {group.label()}")
        caption.setObjectName("caption")
        caption.setToolTip(group.label())
        lay.addWidget(caption)

        badges = QHBoxLayout()
        badges.setSpacing(4)
        for text in group.badges:
            tag = QLabel(text)
            tag.setObjectName("tag")
            tag.setAlignment(Qt.AlignCenter)
            badges.addWidget(tag)
        badges.addStretch(1)
        lay.addLayout(badges)

        card.clicked.connect(lambda g=group: self._preview_history_run(g))
        return card

    def _thumb_pixmap(self, group: RunGroup) -> Optional[QPixmap]:
        for path in [group.sheet, *group.cutouts.values()]:
            if path is not None and path.is_file():
                pix = QPixmap(str(path))
                if not pix.isNull():
                    return pix.scaled(*THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return None

    def _preview_history_run(self, group: RunGroup) -> None:
        """Preview a past run: its sheet and cut-outs in the viewport, its model in the 3D stage."""
        self.preview_run = group
        for card, g in zip(self._history_cards, self.history_runs):  # selection highlight follows the click
            selected = g is group
            if (card.property("selected") is True) != selected:
                card.setProperty("selected", selected)
                repolish(card)
        sheet = group.sheet
        if sheet is not None and sheet.is_file():
            pix = QPixmap(str(sheet))
            if not pix.isNull():
                self.image_view.set_image(pix)
                if not self.generating:
                    self.tab_buttons["sheet"].setChecked(True)
        for view in ("front", "left", "back"):
            path = group.cutouts.get(view)
            pix = QPixmap(str(path)) if path is not None and path.is_file() else None
            self.cutout_views[view].set_image(pix if pix is not None and not pix.isNull() else None)
        glb = group.glb
        self.open_sheet.setEnabled(sheet is not None and sheet.is_file())
        self.open_model.setEnabled(glb is not None and glb.is_file())
        variants = self._variants_for_group(group)
        current = self._primary_variant(variants)
        self._set_model_variants(variants, current)
        if current is not None:
            glb = variants[current]  # the switch's checked state always matches the mesh that loads
        if glb is not None and glb.is_file():
            self._load_model(glb)
            if not self.generating:
                self.tab_buttons["model"].setChecked(True)  # the clicked run's mesh takes the viewport

    def _current_glb(self) -> Optional[Path]:
        """The model the footer buttons act on: the variant the 3D tab shows, else the selected
        history run's, else the last result's."""
        if self._model_variant_current is not None:
            path = self._model_variants.get(self._model_variant_current)
            if path is not None and path.is_file():
                return path
        if self.preview_run is not None:
            return self.preview_run.glb
        return self._primary_glb(self.last) if self.last is not None else None

    def _current_sheet(self) -> Optional[Path]:
        if self.preview_run is not None:
            return self.preview_run.sheet
        if self.last is not None and self.last.image_files:
            return self.last.image_files[0]
        return self.live_sheet

    def _open_current_model(self) -> None:
        glb = self._current_glb()
        if glb is not None:
            self._open_path(glb)

    def _open_current_sheet(self) -> None:
        sheet = self._current_sheet()
        if sheet is not None:
            self._open_path(sheet)

    def _skeleton_page(self) -> QWidget:
        """The editor with live numbers under it: the active joint's values and the figure's proportions."""
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(4)
        lay.addWidget(self.skeleton_view, 1)
        self.joint_readout = QLabel(JOINT_READOUT_HINT)
        self.measure_readout = QLabel("")
        for readout in (self.joint_readout, self.measure_readout):
            readout.setObjectName("caption")
            readout.setAlignment(Qt.AlignHCenter)
            lay.addWidget(readout)
        self.skeleton_view.values.connect(self._show_joint_values)
        self.skeleton_view.changed.connect(self._refresh_measurements)
        self._refresh_measurements()
        return page

    def _progress_hud(self) -> QWidget:
        """The slim docked progress bar shown under the viewport during a run.

        Stage title, "X of 12" counter, progress bar and the step / ETA / elapsed line stay visible
        while the canvas keeps showing the sheet or cut-outs. The chevron reveals the twelve-stage
        checklist; the counter and detail use fixed / monospace widths so ticking numbers cannot
        jitter the layout mid-run.
        """
        hud = QFrame()
        hud.setObjectName("hud")
        hud.setVisible(False)  # only a run shows it; between runs the viewport owns the card
        lay = QVBoxLayout(hud)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(4)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.hud_toggle = QPushButton("\u25b8")
        self.hud_toggle.setObjectName("disclosure")
        self.hud_toggle.setCheckable(True)
        self.hud_toggle.setCursor(Qt.PointingHandCursor)
        self.hud_toggle.setToolTip("Show the stage checklist")
        self.hud_toggle.setFixedWidth(24)
        self.hud_toggle.toggled.connect(self._hud_toggled)
        self.stage_label = QLabel("")
        self.stage_label.setObjectName("heading")
        self.stage_label.setWordWrap(False)
        self.stage_counter = QLabel("")
        self.stage_counter.setObjectName("caption")
        mono = self.stage_counter.font()
        mono.setFamilies(["Cascadia Mono", "Consolas", "monospace"])
        self.stage_counter.setFont(mono)
        self.stage_counter.setFixedWidth(72)  # "12 of 12" fits; the ticking counter never reflows the row
        self.stage_counter.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.hud_toggle)
        row.addWidget(self.stage_label, 1)
        row.addWidget(self.stage_counter)
        lay.addLayout(row)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)

        self.detail_label = QLabel("")
        self.detail_label.setObjectName("muted")
        detail_font = self.detail_label.font()
        detail_font.setFamilies(["Cascadia Mono", "Consolas", "monospace"])
        self.detail_label.setFont(detail_font)
        self.detail_label.setWordWrap(True)  # wraps instead of forcing the HUD wider when a stage runs long
        lay.addWidget(self.detail_label)

        self.idle_label = QLabel("")
        self.idle_label.setObjectName("warn")
        self.idle_label.setWordWrap(True)
        self.idle_label.setVisible(False)
        lay.addWidget(self.idle_label)

        # The checklist lives in a collapsible body: collapsed by default so the HUD stays slim.
        self.checklist_body = QWidget()
        cl = QVBoxLayout(self.checklist_body)
        cl.setContentsMargins(28, 2, 0, 0)
        cl.setSpacing(0)
        self.checklist = QLabel("")
        self.checklist.setTextFormat(Qt.RichText)
        self.checklist.setWordWrap(False)
        cl.addWidget(self.checklist)
        self.checklist_body.setVisible(False)
        lay.addWidget(self.checklist_body)
        return hud

    def _hud_toggled(self, on: bool) -> None:
        self.hud_toggle.setText("\u25be" if on else "\u25b8")
        self.checklist_body.setVisible(on)

    @staticmethod
    def _caption(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("caption")
        return lab

    def _refresh_res_note(self) -> None:
        # One calm line for the chosen size only; the other sizes' reasons stay on their button tooltips.
        opt = self.res_options[self.resolution_key]
        line = RESOLUTION_TEXT[self.resolution_key]
        if opt.warn and opt.note:
            line += f" &nbsp;&middot;&nbsp; <span style='color:{WARN_SOFT}'>{html.escape(opt.note)}</span>"
        self.res_note.setText(line)

    # -- subject / rules -------------------------------------------------------
    def _seed_prompts(self, spec: Optional[CharacterSpec]) -> None:
        """Fill Subject and negative from a spec (or the bundled example when ``spec`` is None).

        The rule chips keep their state: they are the user's standing choices about the boilerplate,
        not part of any saved config. Programmatic writes set ``_seeding_subject`` so the hand-edit
        guard in ``_subject_edited`` does not mistake them for the user typing.
        """
        self._seeding_subject = True
        try:
            if spec is None:
                self.pos_edit.setPlainText(example_subject())
                self._hair_color = EXAMPLE_SPEC["hair_color"]
                neg = example_prompts(self.cfg.prompt_style, self.canvas)[1]
            else:
                self.pos_edit.setPlainText(subject_from_spec(spec))
                self._hair_color = spec.hair_color
                neg = build_prompts(spec, self.cfg.prompt_style, self.canvas)[1]
            self.neg_edit.setPlainText(neg)
        finally:
            self._seeding_subject = False
        self._refresh_conflict_note()

    def _subject_edited(self, _text: str = "") -> None:
        if self._seeding_subject:
            return
        # A hand-written subject speaks for itself: drop the stale hair colour so the hair rule falls
        # back to colourless wording instead of fighting what the user typed. Never rewrites the text.
        self._hair_color = ""
        self._refresh_conflict_note()

    def _rule_toggled(self, key: str, on: bool) -> None:
        self.rule_state[key] = on
        self._refresh_conflict_note()

    def _refresh_conflict_note(self) -> None:
        conflicts = find_conflicts(self.pos_edit.toPlainText(), self.rule_state)
        if conflicts:
            self.conflict_note.setText(
                "<span style='color:" + WARN_SOFT + "'>Subject clashes with a rule: "
                + html.escape(conflicts[0][1]) + "</span>")
        self.conflict_note.setVisible(bool(conflicts))

    def _flash_edit(self, widget: QPlainTextEdit) -> None:
        """Brief cyan border when the assistant rewrites a prompt box; non-blocking, self-clearing."""
        token = object()  # overlapping flashes: only the newest one owns the cue and clears it
        widget.setProperty("flash_token", token)
        widget.setProperty("flash", True)
        repolish(widget)

        def clear() -> None:
            if widget.property("flash_token") is token:
                widget.setProperty("flash", False)
                repolish(widget)

        QTimer.singleShot(900, clear)

    def _composed_positive(self) -> str:
        """The positive prompt for a run: Subject + enabled rules (byte-identical to the old full
        prompt while every rule is on and the subject is untouched)."""
        return compose_positive(self.pos_edit.toPlainText(), self.rule_state,
                                self.cfg.prompt_style, self.canvas, self._hair_color)

    # -- proportions & skeleton -----------------------------------------------
    def _stored_proportions(self) -> dict[str, Any]:
        """Last-used settings from install.json, clamped; the file is user-editable so nothing is trusted."""
        raw = self.cfg.proportions if isinstance(self.cfg.proportions, dict) else {}

        def number(key: str, bounds: tuple[float, float]) -> float:
            try:
                return max(bounds[0], min(bounds[1], float(raw.get(key, PROPORTION_DEFAULTS[key]))))
            except (TypeError, ValueError):
                return PROPORTION_DEFAULTS[key]

        resolution = raw.get("resolution")
        try:
            skeleton = Skeleton.from_dict(raw.get("skeleton"))
        except SkeletonError:
            skeleton = None
        return {
            "height_scale": number("height_scale", HEIGHT_RANGE),
            "head_count": number("head_count", HEAD_RANGE),
            "head_scale_multiplier": number("head_scale_multiplier", MULTIPLIER_RANGE),
            "merge_head": raw.get("merge_head") is True,
            "force_python_merge": raw.get("force_python_merge") is True,
            "symmetry": raw.get("symmetry") is not False,
            "skeleton": skeleton,
            "resolution": resolution if isinstance(resolution, str) else None,
        }

    def _proportions_section(self) -> QWidget:
        stored = self._stored_proportions()
        self.prop_box = QWidget()
        lay = QVBoxLayout(self.prop_box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self._caption("Proportions & Skeleton"))

        lay.addWidget(self._caption("Height scale"))
        # Double-clicking the slider restores the documented default (PROPORTION_DEFAULTS); dragging is untouched.
        self.height_slider = ResettableSlider(Qt.Horizontal, round(PROPORTION_DEFAULTS["height_scale"] * 100))
        self.height_slider.setRange(round(HEIGHT_RANGE[0] * 100), round(HEIGHT_RANGE[1] * 100))
        self.height_slider.setToolTip("Double-click to reset to the default height.")
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(*HEIGHT_RANGE)
        self.height_spin.setDecimals(2)
        self.height_spin.setSingleStep(0.01)
        self.height_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.height_spin.setFixedWidth(72)
        digits = self.height_spin.font()
        digits.setFamilies(["Cascadia Mono", "Consolas", "monospace"])  # fixed-width digits: the readout stops jittering while dragging
        self.height_spin.setFont(digits)
        self.height_spin.setToolTip("Figure height on the wireframe. 1.0 fills about 90% of the frame.")
        self._set_height(stored["height_scale"])
        self.height_slider.valueChanged.connect(lambda v: self._height_changed(v / 100))
        self.height_spin.valueChanged.connect(self._height_changed)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.height_slider, 1)
        row.addWidget(self.height_spin)
        lay.addLayout(row)

        lay.addWidget(self._caption("Head count (heads tall)"))
        self.head_slider = ResettableSlider(Qt.Horizontal, round(PROPORTION_DEFAULTS["head_count"] * HEAD_STEPS_PER_UNIT))
        self.head_slider.setRange(round(HEAD_RANGE[0] * HEAD_STEPS_PER_UNIT), round(HEAD_RANGE[1] * HEAD_STEPS_PER_UNIT))
        self.head_slider.setToolTip("Double-click to reset to the default head count.")
        self.head_label = QLabel("")
        self.head_label.setFixedWidth(72)
        self.head_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.head_slider, 1)
        row.addWidget(self.head_label)
        lay.addLayout(row)
        self.head_preset_buttons: dict[float, QPushButton] = {}
        row = QHBoxLayout()
        row.setSpacing(8)
        for name, count in HEAD_PRESETS:
            btn = QPushButton(f"{name}  {count:g}")
            btn.setObjectName("seg")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, c=count: self._head_preset(c))
            self.head_preset_buttons[count] = btn
            row.addWidget(btn, 1)
        lay.addLayout(row)
        self._set_head(stored["head_count"])
        self.head_slider.valueChanged.connect(self._head_changed)

        # The wireframe resolution combo is built in _inspector_panel and lives in the Pipeline tab's
        # Advanced disclosure: it auto-follows the Sheet size choice and only acts as an override.

        lay.addWidget(self._caption("Pose preset"))
        self.pose_preset_buttons: dict[str, QPushButton] = {}
        row = QHBoxLayout()
        row.setSpacing(8)
        for key, text in POSE_PRESETS.items():
            btn = QPushButton(text)
            btn.setObjectName("seg")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self._pose_preset(k))
            self.pose_preset_buttons[key] = btn
            row.addWidget(btn, 1)
        lay.addLayout(row)
        self._sync_pose_presets()

        lay.addWidget(self._caption("Kibbe type"))
        self.kibbe_combo = QComboBox()
        self.kibbe_combo.addItem("None (neutral frame)", "")
        family = None
        for key, kibbe in KIBBE.items():
            if kibbe.family != family:
                family = kibbe.family
                self.kibbe_combo.insertSeparator(self.kibbe_combo.count())
            self.kibbe_combo.addItem(kibbe.label, key)
            self.kibbe_combo.setItemData(self.kibbe_combo.count() - 1, kibbe.summary, Qt.ToolTipRole)
        self.kibbe_note = QLabel("")
        self.kibbe_note.setObjectName("muted")
        self.kibbe_note.setWordWrap(True)
        self._sync_frame_combo()
        self.kibbe_combo.currentIndexChanged.connect(self._kibbe_selected)
        lay.addWidget(self.kibbe_combo)
        lay.addWidget(self.kibbe_note)

        self.symmetry_check = QCheckBox("Left / right symmetry")
        self.symmetry_check.setToolTip("Dragging a left joint mirrors the right one around the centerline, and the other way round.")
        self.symmetry_check.setChecked(stored["symmetry"])
        self.symmetry_check.toggled.connect(self._symmetry_toggled)
        self.reset_pose_btn = QPushButton("Reset to proportional")
        self.reset_pose_btn.setObjectName("ghost")
        self.reset_pose_btn.setToolTip("Throw away dragged joints and rebuild the skeleton from the sliders and the chosen preset.")
        self.reset_pose_btn.clicked.connect(self._reset_pose)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.symmetry_check, 1)
        row.addWidget(self.reset_pose_btn)
        lay.addLayout(row)

        self.save_pose_btn = QPushButton("Save skeleton...")
        self.save_pose_btn.clicked.connect(self._save_skeleton_dialog)
        self.load_pose_btn = QPushButton("Load skeleton...")
        self.load_pose_btn.clicked.connect(self._load_skeleton_dialog)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.save_pose_btn, 1)
        row.addWidget(self.load_pose_btn, 1)
        lay.addLayout(row)
        hint = QLabel("Drag the handles on the Skeleton tab. The wireframe is drawn when you press Generate.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        return self.prop_box

    def _set_height(self, value: float) -> None:
        for widget, v in ((self.height_slider, round(value * 100)), (self.height_spin, round(value, 2))):
            widget.blockSignals(True)
            widget.setValue(v)
            widget.blockSignals(False)

    def _height_changed(self, value: float) -> None:
        self._set_height(value)
        self._sync_skeleton()

    def _head_count(self) -> float:
        return self.head_slider.value() / HEAD_STEPS_PER_UNIT

    def _set_head(self, count: float) -> None:
        self.head_slider.blockSignals(True)
        self.head_slider.setValue(round(count * HEAD_STEPS_PER_UNIT))
        self.head_slider.blockSignals(False)
        self.head_label.setText(f"{self._head_count():g} heads")
        for preset, btn in self.head_preset_buttons.items():
            btn.setChecked(preset == self._head_count())

    def _head_changed(self, _value: int = 0) -> None:
        self._set_head(self._head_count())
        self._sync_skeleton()

    def _head_preset(self, count: float) -> None:
        self._set_head(count)
        self._sync_skeleton()

    def _mult_changed(self, _value: int = 0) -> None:
        self.mult_label.setText(f"{self.mult_slider.value() / 100:.2f}\u00d7")

    def _merge_toggled(self, on: bool) -> None:
        for widget in (self.mult_caption, self.mult_slider, self.mult_label, self.backend_caption, self.backend_combo):
            widget.setEnabled(on)

    def _refresh_wire_options(self) -> None:
        """Grey out the wireframe sizes this model cannot use, with the same reason as the sheet size buttons."""
        for i in range(self.wire_combo.count()):
            opt = self.res_options[self.wire_combo.itemData(i)]
            self.wire_combo.model().item(i).setEnabled(opt.enabled)
            self.wire_combo.setItemData(i, opt.note, Qt.ToolTipRole)
        self._sync_wire_combo()

    def _sync_wire_combo(self) -> None:
        self.wire_combo.blockSignals(True)
        self.wire_combo.setCurrentIndex(self.wire_combo.findData(self.resolution_key))
        self.wire_combo.blockSignals(False)

    def _wire_combo_changed(self, index: int) -> None:
        """The wireframe has the size of the sheet it guides, so this is the sheet size choice."""
        key = self.wire_combo.itemData(index)
        if key in self.res_buttons and self.res_options[key].enabled:
            self.res_buttons[key].setChecked(True)
        else:
            self._sync_wire_combo()

    def _pose_params(self) -> PoseParams:
        """The skeleton's body parameters with height and head count taken from the controls."""
        return replace(self.skeleton.params, height_scale=round(self.height_spin.value(), 2), head_count=self._head_count())

    def _load_pose(self, params: PoseParams) -> None:
        """Adopt the assistant's body parameters (they replace a chosen Kibbe type); dragged joints keep their offset."""
        self._set_height(max(HEIGHT_RANGE[0], min(HEIGHT_RANGE[1], params.height_scale)))
        self._set_head(params.head_count)
        self.skeleton.retarget(replace(params, height_scale=round(self.height_spin.value(), 2), head_count=self._head_count()), frame="")
        self._sync_frame_combo()
        self._refresh_skeleton_view()

    def _sync_skeleton(self) -> None:
        self.skeleton.retarget(self._pose_params())
        self._refresh_skeleton_view()

    def _refresh_skeleton_view(self) -> None:
        self.skeleton_view.update()
        self._refresh_measurements()

    def _refresh_measurements(self) -> None:
        m = measurements(self.skeleton)
        self.measure_readout.setText(
            f"{self.skeleton.params.head_count:g} heads tall  \u00b7  figure {m['height']:.0%} of the frame  \u00b7  "
            f"shoulders {m['shoulders']:.0%}  \u00b7  hips {m['hips']:.0%}  \u00b7  shoulder:hip {m['shoulder_hip_ratio']:.2f}  \u00b7  "
            f"legs {m['legs']:.0%}  \u00b7  arms {m['arms']:.0%}")

    def _show_joint_values(self, text: str) -> None:
        self.joint_readout.setText(text or JOINT_READOUT_HINT)

    def _set_skeleton(self, skeleton: Skeleton) -> None:
        self.skeleton = skeleton
        self.skeleton_view.set_skeleton(skeleton)
        self._sync_pose_presets()
        self._sync_frame_combo()
        self._refresh_measurements()

    def _sync_pose_presets(self) -> None:
        for key, btn in self.pose_preset_buttons.items():
            btn.setChecked(key == self.skeleton.preset)

    def _sync_frame_combo(self) -> None:
        self.kibbe_combo.blockSignals(True)
        self.kibbe_combo.setCurrentIndex(max(0, self.kibbe_combo.findData(self.skeleton.frame)))
        self.kibbe_combo.blockSignals(False)
        kibbe = KIBBE.get(self.skeleton.frame)
        self.kibbe_note.setText(f"{kibbe.family} family: {kibbe.summary}" if kibbe else "")
        self.kibbe_note.setVisible(kibbe is not None)

    def _kibbe_selected(self, index: int) -> None:
        """Load the chosen type's proportions into the sliders and rebuild the skeleton in the editor."""
        key = self.kibbe_combo.itemData(index)
        if key is None:  # a separator
            return
        params = frame_params(key, self._pose_params())
        self._set_height(max(HEIGHT_RANGE[0], min(HEIGHT_RANGE[1], params.height_scale)))
        self._set_head(params.head_count)
        self.skeleton.reset(replace(params, height_scale=round(self.height_spin.value(), 2), head_count=self._head_count()), frame=key)
        self._sync_frame_combo()
        self._refresh_skeleton_view()

    def _pose_preset(self, key: str) -> None:
        self.skeleton.reset(self._pose_params(), key)
        self._sync_pose_presets()
        self._refresh_skeleton_view()

    def _reset_pose(self) -> None:
        self.skeleton.reset(self._pose_params())
        self._refresh_skeleton_view()

    def _symmetry_toggled(self, on: bool) -> None:
        self.skeleton_view.symmetry = on

    def _skeleton_hover(self, text: str) -> None:
        if text:
            self.statusBar().showMessage(text)
        else:
            self.statusBar().clearMessage()

    def _show_preview_tab(self, key: str) -> None:
        self.preview_tab = key
        # The docked HUD owns progress now, so tab switching stays live during a run: the viewport
        # shows whatever the user picks while the sheet / cut-outs keep arriving underneath it.
        # Every page (including the 3D model) lives in the stack, so each gets the full viewport.
        self.preview_stack.setCurrentIndex({"sheet": 0, "cutouts": 1, "skeleton": 2, "model": 3}[key])

    def _save_skeleton_to(self, path: Path) -> None:
        path.write_text(json.dumps(self.skeleton.to_dict(), indent=2), encoding="utf-8")

    def _load_skeleton_from(self, path: Path) -> None:
        """Replace the skeleton with a saved one; the sliders follow its proportions."""
        try:
            skeleton = Skeleton.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:  # JSONDecodeError and SkeletonError are both ValueErrors
            QMessageBox.warning(self, APP_TITLE, f"Could not load the skeleton from {path.name}.\n\n{exc}")
            return
        self._set_height(max(HEIGHT_RANGE[0], min(HEIGHT_RANGE[1], skeleton.params.height_scale)))
        self._set_head(skeleton.params.head_count)
        self._set_skeleton(skeleton)

    def _save_skeleton_dialog(self) -> None:
        name, _ = QFileDialog.getSaveFileName(self, "Save skeleton", "skeleton.json", "Skeleton (*.json)")
        if name:
            try:
                self._save_skeleton_to(Path(name))
            except OSError as exc:
                QMessageBox.warning(self, APP_TITLE, f"Could not save the skeleton.\n\n{exc}")

    def _load_skeleton_dialog(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Load skeleton", "", "Skeleton (*.json)")
        if name:
            self._load_skeleton_from(Path(name))

    def _proportions_state(self) -> dict[str, Any]:
        return {
            "height_scale": round(self.height_spin.value(), 2),
            "head_count": self._head_count(),
            "resolution": self.resolution_key,
            "head_scale_multiplier": self.mult_slider.value() / 100,
            "merge_head": self.merge_check.isChecked(),
            "force_python_merge": bool(self.backend_combo.currentData()),
            "symmetry": self.symmetry_check.isChecked(),
            "skeleton": self.skeleton.to_dict(),
        }

    def _save_proportions(self) -> None:
        self.cfg.proportions = self._proportions_state()
        try:
            self.cfg.save()
        except OSError as exc:
            self.statusBar().showMessage(f"Could not remember the proportion settings: {exc}", 8000)

    @staticmethod
    def _primary_glb(result: RunResult) -> Path:
        return (result.merged_glb_files or result.glb_files)[0]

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
        # A pasted full prompt in the Subject keeps its frame size in step; the flag stops this programmatic
        # rewrite from being mistaken for a hand edit (which would drop the hair colour hint). The composed
        # prompt picks the new canvas up at Generate time either way.
        self._seeding_subject = True
        try:
            for edit in (self.pos_edit, self.neg_edit):
                text = edit.toPlainText()
                if f"{old_w}x{old_h} frame" in text:
                    edit.setPlainText(text.replace(f"{old_w}x{old_h} frame", f"{new_w}x{new_h} frame"))
        finally:
            self._seeding_subject = False
        self._refresh_res_note()
        self._sync_wire_combo()
        self.skeleton_view.export_size = self.canvas
        self.skeleton_view.values.emit("")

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
            self._seed_prompts(self.spec)  # subject + negative re-seeded for the new style; rules keep their state
        self.workflow = json.loads(self.cfg.workflow_path.read_text(encoding="utf-8"))
        self.res_options = self._resolution_options()
        for key, rb in self.res_buttons.items():
            rb.setEnabled(self.res_options[key].enabled)
            rb.setToolTip(self.res_options[key].note)
        key = self.resolution_key if self.res_options[self.resolution_key].enabled else best_resolution(self.res_options)
        self.res_buttons[key].setChecked(True)
        self._refresh_res_note()
        self._refresh_wire_options()
        self.neg_note.setVisible(self.cfg.image_model == "zimage")
        self.model_btn.setText(self._model_button_text())
        self.model_btn.setToolTip(self._model_button_tooltip())
        self.statusBar().showMessage(f"Switched to {self._model_label()}.", 8000)

    # -- services -------------------------------------------------------------
    def _poll_vram(self) -> None:
        """Read /system_stats off the UI thread for the header pill; never blocks, never assumes CUDA."""
        if self._vram_inflight:
            return  # a read is still out: skip this tick rather than pile up threads
        self._vram_inflight = True
        self._run_async(lambda: vram_stats(self.cfg.comfy_url), self._vram_polled, self._vram_unreadable)

    def _vram_polled(self, stats: Optional[tuple]) -> None:
        self._vram_inflight = False
        used, total = stats if stats is not None else (None, None)
        self.vram_pill.set_stats(used, total)

    def _vram_unreadable(self, _msg: str) -> None:
        """The read itself failed: degrade to the subtle "VRAM: —" state without logging noise."""
        self._vram_inflight = False
        self.vram_pill.set_stats(None, None)

    def _update_service_label(self) -> None:
        # While a run is in flight the window knows the engine is busy; show that instead of a frozen "ready".
        engine = "generating" if self.generating else self.comfy_state
        parts = [("Image engine", engine)]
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
        self._llm_recheck.stop()
        self._update_service_label()
        self._refresh_llm_status()
        self._pump_chat()

    def _llm_failed(self, msg: str) -> None:
        self.llm_state = "failed"
        self.chat_queue.clear()
        self._llm_recheck.stop()
        self._update_service_label()
        self._refresh_llm_status()
        self._chat_add("Assistant", f"<span style='color:{ERR}'>I could not start: {msg}</span><br>"
                                    "You can still edit the prompts and press Generate. Restart Eidolon to try the assistant again.")

    def _refresh_llm_status(self) -> None:
        # One line each: the label sits above the chat log, so a state swap that rewraps to two lines
        # would bounce every control below it. The full guidance lives in the tooltip instead.
        if self.llm_state == "starting":
            text = "Assistant is starting up\u2026"
            tip = "This can take up to a minute. You can type now and I will answer when ready."
            name = "warn"
        elif self.llm_state == "failed":
            text = "Assistant unavailable."
            tip = "Use the prompt boxes instead."
            name = "bad"
        elif self.chat_busy:
            text, tip, name = "Assistant is thinking...", "", "muted"
        else:
            text, tip, name = "Assistant ready.", "", "good"
        self.llm_status.setText(text)
        self.llm_status.setToolTip(tip)
        if self.llm_status.objectName() != name:  # repolish only on a real style change, never redundantly
            self.llm_status.setObjectName(name)
            repolish(self.llm_status)

    # -- chat -----------------------------------------------------------------
    def _refresh_send_btn(self, _text: str = "") -> None:
        self.send_btn.setEnabled(bool(self.chat_input.text().strip()))

    def _send_chat(self) -> None:
        text = self.chat_input.text().strip()
        if not text or not self.llm:
            return
        self.chat_input.clear()
        self._chat_add("You", text)
        if self.llm_state == "failed":
            self._chat_add("Assistant", "I am not available right now. Please edit the prompts instead.")
            return
        self.chat_queue.append((text, 0))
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
            text, attempts = self.chat_queue.pop(0)  # (text, attempts): the retry cap survives restarts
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
        self._load_pose(spec.pose_params)
        # The assistant's rewrite lands as Subject text + the standing rule chips, never as raw boilerplate:
        # with every rule on the composed prompt still equals build_prompts(spec) byte for byte.
        self._seed_prompts(spec)
        self._flash_edit(self.pos_edit)
        self._flash_edit(self.neg_edit)
        self._chat_add("Assistant",
                       f"<i>{spec.description}</i><br>Build: {spec.build}<br>Outfit: {spec.outfit}"
                       + (f"<br>Hair: {spec.hair_color}" if spec.hair_color else "")
                       + f"<br>Body guide: {spec.pose_params.head_count:g} heads tall, "
                         f"shoulders x{spec.pose_params.shoulder_width:g}, hips x{spec.pose_params.hip_width:g}"
                       + "<br><br>The prompts are updated. Press <b>Generate 3D model</b> when ready, or ask for changes.")
        self._refresh_llm_status()
        self._pump_chat()

    def _chat_err(self, msg: str) -> None:
        self.chat_busy = False
        inflight, self._inflight = self._inflight, None
        if is_unavailable(msg) and inflight is not None and inflight[1] < 1:
            # The server is not answering (still loading, or it stopped): restart it and retry the message once.
            # The attempts counter rides along in the queue so a persistently dead server cannot loop forever.
            self.llm_state = "starting"
            self._told_waiting = True
            self._update_service_label()
            self._refresh_llm_status()
            self._chat_add("Assistant", "<i>I lost my connection. Restarting, then I will answer.</i>")
            self.chat_queue.insert(0, (inflight[0], inflight[1] + 1))
            self._run_async(self._start_llm, self._llm_ready, self._llm_failed)
            return
        # Final failure: never loop, never swallow the real error. HTTP 4xx/5xx responses are shown as-is
        # and never restart the server; only true connection failures and 5xx leave the "ready" state.
        self._log_chat_error(msg)
        broken = is_unavailable(msg) or is_server_error(msg)
        if inflight is not None and broken:
            self.chat_queue.insert(0, inflight)  # kept for when the assistant recovers; its retry is already spent
        summary = msg if len(msg) <= 280 else msg[:280].rstrip() + "\u2026"
        self._chat_add("Assistant", f"<span style='color:{ERR}'>{html.escape(summary)}</span>")
        if broken:
            # The assistant cannot serve chat right now: the top-bar dot must stop claiming "ready".
            self.llm_state = "failed"
            self._update_service_label()
            self._refresh_llm_status()
            self._schedule_llm_recheck()
        else:
            # 4xx: the server answered, only this request was rejected. Stay usable and keep pumping.
            self._refresh_llm_status()
        self._pump_chat()

    def _log_chat_error(self, msg: str) -> None:
        """Keep the full error text on disk (logs\\llm.log); the chat log only shows a truncated summary."""
        try:
            self.cfg.logs_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(self.cfg.logs_dir / "llm.log", "a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] chat error: {msg}\n")
        except OSError:
            pass  # logging must never break the chat flow

    def _schedule_llm_recheck(self) -> None:
        if self.llm and not self._llm_recheck.isActive():
            self._llm_recheck.start()

    def _recheck_llm(self) -> None:
        """Background /health poll while the assistant is in a chat-failed state (never blocks the UI)."""
        if self.llm_state != "failed":
            self._llm_recheck.stop()
            return
        self._run_async(lambda: self.services.llm_running(), self._llm_recheck_ok, lambda _msg: None)

    def _llm_recheck_ok(self, running: bool) -> None:
        if not running or self.llm_state != "failed":
            return
        self._llm_recheck.stop()
        self.llm_state = "ready"  # healthy again: clear the dot and answer whatever is still queued
        self._update_service_label()
        self._refresh_llm_status()
        self._pump_chat()

    # -- generate -------------------------------------------------------------
    def _reset_example(self) -> None:
        self._seed_prompts(None)  # example subject + baseline negative; the rule chips are reset below
        self.spec = None
        for key, chip in self.rule_chips.items():  # a full reset also restores every boilerplate rule
            self.rule_state[key] = True
            chip.setChecked(True)
        self._refresh_conflict_note()

    def _generate(self) -> None:
        # The Subject edit and the negative box are what the user typed; the run gets the composed
        # prompt (subject + enabled boilerplate rules). With every rule on this equals the old text.
        pos, neg = self._composed_positive().strip(), self.neg_edit.toPlainText().strip()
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
        size = self.canvas
        in_dir = self.cfg.comfy_dir / "input"
        skeleton = self.skeleton.copy()
        try:  # CPU only: the edited skeleton becomes the ControlNet strip before anything is queued
            wireframe = write_wireframe(skeleton, size, in_dir)
        except OSError as exc:
            QMessageBox.warning(self, APP_TITLE, f"Could not write the wireframe image.\n\n{exc}")
            return
        self._save_proportions()
        self.cancel.clear()
        self.generating = True
        self._update_service_label()  # the engine dot flips to "generating" for the whole run
        self.gen_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        # The docked HUD replaces the old full-viewport progress page: the canvas keeps showing
        # whatever tab is up, so every stale image of the previous run is cleared here instead.
        self.hud.setVisible(True)
        self.hud_toggle.setChecked(False)  # the checklist starts collapsed for every run
        self.stage_counter.setText("")
        self.preview_run = None
        self.live_sheet = None
        self.cutout_files.clear()
        self._sheet_shown = False
        self.image_view.set_image(None)
        for iv in self.cutout_views.values():
            iv.set_image(None)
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
        self.prop_box.setEnabled(False)
        self.merge_box.setEnabled(False)  # head merge lives in the Pipeline tab now: lock it with the run controls
        self.wire_combo.setEnabled(False)  # lives in the Pipeline tab's Advanced disclosure: same reason
        merge = self.merge_check.isChecked()
        multiplier = self.mult_slider.value() / 100
        force_python = bool(self.backend_combo.currentData())

        def job() -> RunResult:
            return run_pipeline(
                self.cfg.comfy_url, workflow, pos, neg, self.cfg.comfy_dir / "output", seed, self.cancel,
                lambda snap: self.progress_signal.emit(snap), resolution=size,
                pose_params=skeleton.params, wireframe_files=wireframe, input_dir=in_dir,
                run_head_pass=merge, merge_head=merge, force_python_merge=force_python,
                head_scale_multiplier=multiplier,
                blender_path=Path(self.cfg.blender_path) if self.cfg.blender_path else None,
                on_files=lambda paths: self.files_signal.emit(paths),  # live sheet / cut-out preview
            )

        self._run_async(job, self._gen_ok, self._gen_err)

    def _on_progress(self, snap: Snapshot) -> None:
        if snap.fraction is None:
            self.bar.setRange(0, 0)  # no live progress available: busy indicator
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(snap.fraction * 1000))
        self.stage_label.setText(snap.headline)
        self.stage_counter.setText(f"{snap.stage_index} of {snap.stage_count}" if snap.stage_count else "")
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

    def _on_run_files(self, paths: list) -> None:
        """Live preview of files the running job has just saved.

        Stale images cannot reach here: the orchestrator only reports files written after this run
        started (matched by mtime), and _generate cleared the viewport at the start of the run.
        """
        for path in paths:
            kind = classify(path)
            if kind == "sheet":
                pix = QPixmap(str(path))
                if pix.isNull():
                    continue
                self.image_view.set_image(pix)
                self.live_sheet = path
                if not self._sheet_shown:  # the finished sheet takes over the viewport once per run
                    self._sheet_shown = True
                    self.tab_buttons["sheet"].setChecked(True)
            elif kind in ("front", "left", "back"):
                pix = QPixmap(str(path))
                if pix.isNull():
                    continue
                self.cutout_views[kind].set_image(pix)
                self.cutout_files[kind] = path

    def _drop_files(self, paths: list[Path]) -> None:
        """Drag-and-drop onto the viewport: a .png previews on the Character sheet tab, a .glb loads into the 3D stage.

        Ignored while a run is in flight so a drop cannot clobber the live preview; unreadable or missing
        files are skipped quietly. The skeleton editor's own handle dragging is unaffected: it lives inside
        the stack and only ever sees mouse press / move / release events.
        """
        if self.generating:
            return
        for path in paths:
            suffix = path.suffix.lower()
            if suffix == ".png":
                pix = QPixmap(str(path))
                if pix.isNull():
                    continue  # unreadable image: ignore quietly, like a missing file
                self.preview_run = None  # the drop supersedes any filmstrip selection, exactly as a new run does
                self.image_view.set_image(pix)
                self.live_sheet = path
                self.tab_buttons["sheet"].setChecked(True)
            elif suffix == ".glb":
                if not path.is_file():
                    continue
                self._set_model_variants({}, None)  # a dropped file stands alone: no Raw / Merged choice
                self._load_model(path)  # load failures surface through the existing _model_failed note
                self.tab_buttons["model"].setChecked(True)  # ...and reveal it on the 3D tab

    def _cancel(self) -> None:
        self.cancel.set()
        self.cancel_btn.setEnabled(False)

    def _gen_done(self) -> None:
        self.generating = False
        self._update_service_label()  # back to "ready" (or the failed state) once the run ends
        for key, rb in self.res_buttons.items():
            rb.setEnabled(self.res_options[key].enabled)
        self.prop_box.setEnabled(True)
        self.merge_box.setEnabled(True)
        self.wire_combo.setEnabled(True)
        self.bar.setRange(0, 1000)
        self.hud.setVisible(False)  # the docked HUD only lives for the duration of a run
        self._show_preview_tab(self.preview_tab)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(True)
        self.gen_btn.setEnabled(self.ready)
        self.statusBar().clearMessage()

    def _gen_ok(self, result: RunResult) -> None:
        self.last = result
        self.preview_run = None  # the fresh result supersedes any filmstrip selection
        self._gen_done()
        for path in result.image_files:  # the run's own files: fill the cut-out views as well
            kind = classify(path)
            if kind in ("front", "left", "back"):
                pix = QPixmap(str(path))
                if not pix.isNull():
                    self.cutout_views[kind].set_image(pix)
                    self.cutout_files[kind] = path
        if result.image_files:
            self.image_view.set_image(QPixmap(str(result.image_files[0])))
            self.tab_buttons["sheet"].setChecked(True)
        seeds = ", ".join(f"{v}" for v in result.seeds.values())
        glb = self._primary_glb(result)
        merged = f" (head merged with the {html.escape(result.merge_backend)} backend)" if result.merged_glb_files else ""
        self.result_label.setText(f"<span style='color:{OK}'><b>Done.</b></span> Saved to {html.escape(str(glb))}{merged}<br>"
                                  f"<span style='color:{MUTED}'>Seeds used: {seeds}</span>")
        self.open_model.setEnabled(True)
        self.open_sheet.setEnabled(bool(result.image_files))
        variants = self._variants_for_result(result)
        self._set_model_variants(variants, self._primary_variant(variants))
        self._load_model(glb)
        if self.strip_toggle.isChecked():  # keep an expanded filmstrip current after every run
            self._scan_history()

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
        # Re-apply the viewport controls: the widget may be new, and the toggles are the user's choices.
        self.model_view.set_spinning(self.turntable_btn.isChecked())
        active = next((key for key, btn in self.shading_buttons.items() if btn.isChecked()), "lit")
        self.model_view.set_shading(active)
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
        self._llm_recheck.stop()
        self._vram_timer.stop()
        if self.model_view is not None:
            self.model_view.set_spinning(False)  # the turntable must not outlive the window
        self.services.stop_all()
        event.accept()


def run_app(cfg: InstallConfig) -> int:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    win = MainWindow(cfg)
    win.show()
    apply_window_chrome(win)
    return app.exec()
