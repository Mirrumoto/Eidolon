import json
import os
import threading
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QPointF, QMimeData, QUrl, Qt  # noqa: E402
from PySide6.QtGui import QHideEvent, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame, QMessageBox  # noqa: E402

from pipeline_installer.config import GpuChoice, InstallConfig, LlmConfig  # noqa: E402
from pipeline_installer.gui import app_window  # noqa: E402
from pipeline_installer.gui.styles import QSS  # noqa: E402
from pipeline_installer.gui.wizard import (  # noqa: E402
    FinishPage, InstallPage, LicensePage, ReviewPage, ScanPage, SettingsPage, WizardState, WizardWindow,
)
from pipeline_installer.manifest import Manifest  # noqa: E402
from pipeline_installer.paths import assets_path  # noqa: E402
from pipeline_installer.runtime.prompts import (  # noqa: E402
    CharacterSpec, example_prompts, example_subject, subject_from_spec,
)


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyleSheet(QSS)
    return a


def wait_for(app, cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def make_window(app, profile, tmp_path):
    state = WizardState(Manifest.load(), profile)
    state.sel.install_dir = str(tmp_path / "install")
    win = WizardWindow(state)
    win.show()
    win.go(1)
    scan: ScanPage = win.pages[1]
    assert wait_for(app, lambda: state.report is not None and scan.can_advance()), "scan did not finish"
    return win, state


def test_full_walkthrough_dry_run(app, tmp_path):
    win, state = make_window(app, "amd-24", tmp_path)
    assert state.sel.gpu_id == "amd:0"
    assert win.next_btn.isEnabled()

    win.go(2)
    settings: SettingsPage = win.pages[2]
    assert settings.model_cards["chroma"]["radio"].isEnabled()
    settings.model_cards["sdxl"]["radio"].setChecked(True)
    settings.content_radios["uncensored"].setChecked(True)
    assert state.sel.image_model == "sdxl" and state.sel.content == "uncensored"
    assert settings.llm_rows["small"]["radio"].isEnabled()
    settings.llm_rows["small"]["radio"].setChecked(True)
    assert state.sel.llm_size == "small"
    assert settings.vram.rows.count() == 1  # assistant shares the image card
    assert "Lustify" in str(state.manifest.image_models["sdxl"]["variants"][state.sel.variant_key(state.manifest)]["label"])
    assert win.next_btn.isEnabled()

    win.go(3)
    lic: LicensePage = win.pages[3]
    assert not win.next_btn.isEnabled()
    for _id, cb in lic.checks:
        cb.setChecked(True)
    assert win.next_btn.isEnabled()
    assert "flux" not in [i for i, _ in lic.checks]  # only shown for Chroma
    assert "openrail" in [i for i, _ in lic.checks]

    win.go(4)
    review: ReviewPage = win.pages[4]
    html = review.view.toPlainText()
    assert "Lustify" in html and "Qwen3 4B" in html and "AMD ROCm" in html

    win.go(5)
    install: InstallPage = win.pages[5]
    assert wait_for(app, lambda: isinstance(win.pages[win.index], FinishPage), 30)
    finish: FinishPage = win.pages[6]
    assert state.result is not None and "Simulation" in finish.heading.text()
    assert not (tmp_path / "install").exists()
    win.close()


def test_low_vram_card_warns_and_hides_llm(app, tmp_path):
    win, state = make_window(app, "nvidia-12", tmp_path)
    win.go(2)
    s: SettingsPage = win.pages[2]
    assert s.model_cards["chroma"]["radio"].isEnabled() and "slower" in s.model_cards["chroma"]["note"].text()
    assert not s.llm_rows["small"]["radio"].isEnabled()
    assert state.sel.image_model == "zimage" or state.sel.image_model == "sdxl"  # recommended without a warning
    win.close()


def test_unsupported_hardware_blocks_install(app, tmp_path):
    state = WizardState(Manifest.load(), "unsupported")
    win = WizardWindow(state)
    win.show()
    win.go(1)
    assert wait_for(app, lambda: state.report is not None)
    app.processEvents()
    assert not win.next_btn.isEnabled()
    win.close()


def test_dual_gpu_enables_assistant_on_second_card(app, tmp_path):
    win, state = make_window(app, "dual", tmp_path)
    win.go(2)
    s: SettingsPage = win.pages[2]
    s.model_cards["chroma"]["radio"].setChecked(True)
    s.llm_rows["medium"]["radio"].setChecked(True)
    assert state.sel.llm_size == "medium" and state.sel.llm_placement.gpu_id == "nvidia:0"
    assert s.vram.rows.count() == 2  # one bar per card
    win.close()


def make_cfg(tmp_path, with_llm, vram=24.0, model="chroma", variant="uncanny"):
    return InstallConfig(
        install_dir=str(tmp_path), app_version="1.0.0", image_model=model, variant=variant, content="standard",
        prompt_style="sdxl" if model == "sdxl" else "t5",
        gpu=GpuChoice("amd:0", "AMD Radeon RX 7900 XT", "amd", 0, "gfx1100", vram),
        llm=LlmConfig("small", "Qwen3 4B", "llm/models/q.gguf", "gpu", "AMD", 0) if with_llm else None,
    )


@pytest.fixture()
def no_services(monkeypatch):
    monkeypatch.setattr(app_window.ServiceManager, "start_comfy", lambda self, timeout=0: None)
    monkeypatch.setattr(app_window.ServiceManager, "start_llm", lambda self, timeout=0: None)
    monkeypatch.setattr(app_window.ServiceManager, "stop_all", lambda self: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)


def test_app_without_llm_shows_prefilled_prompts(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    assert win.llm is None and not hasattr(win, "chat")
    # The Subject edit holds the character only; the boilerplate lives in the rule chips and is
    # composed into the prompt at Generate time (every rule on by default).
    assert win.pos_edit.toPlainText() == example_subject()
    assert win._composed_positive().startswith("character turnaround sheet")
    assert win.neg_edit.toPlainText().startswith("four figures")
    assert win.gen_btn.isEnabled()
    win.close()


def test_app_chat_updates_prompts(app, tmp_path, no_services, monkeypatch):
    spec = CharacterSpec("a tired soldier in his forties", "stocky build", "a fitted olive green shirt", "black", "tattoos")
    monkeypatch.setattr(app_window.LlmClient, "extract_spec", lambda self, text, previous=None: spec)
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.ready)
    win.chat_input.setText("a tired soldier")
    win._send_chat()
    assert wait_for(app, lambda: win.spec is not None)
    assert "tired soldier" in win.pos_edit.toPlainText()
    assert win.neg_edit.toPlainText().endswith("tattoos")
    assert not win.send_btn.isEnabled()  # the send cleared the input, so Send dims again...
    win.chat_input.setText("make her older")
    assert win.send_btn.isEnabled()  # ...and lights up as soon as there is something to send
    win.close()


# -- subject / rule split ------------------------------------------------------------------------
def test_concept_page_seeds_the_subject_and_keeps_the_rules_collapsed(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    assert win.pos_edit.toPlainText() == example_subject()  # the character only, no boilerplate
    assert all(win.rule_state.values()) and all(chip.isChecked() for chip in win.rule_chips.values())
    assert win.rules_body.isHidden()  # collapsed by default: the tab stays tight beside the chat log
    # ...but a run still gets the full turnaround prompt, byte for byte the old default output.
    assert win._composed_positive() == example_prompts("t5", win.canvas)[0]
    win.close()


def test_rule_chip_toggles_compose_and_the_conflict_note(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win.rule_chips["skin"].setChecked(False)  # toggling a chip updates the rule state...
    assert not win.rule_state["skin"] and "matte fabric" not in win._composed_positive()  # ...and the composed prompt
    win.pos_edit.setPlainText("a fully nude figure")
    assert win.conflict_note.isHidden()  # skin rule off: nothing to clash with
    win.rule_chips["skin"].setChecked(True)
    assert not win.conflict_note.isHidden() and "matte-fabric" in win.conflict_note.text()  # the WARN_SOFT inline note
    win.pos_edit.setPlainText(example_subject())
    assert win.conflict_note.isHidden()  # a normal subject clears the note again; user text is never rewritten
    win.close()


def test_reset_example_restores_the_subject_and_every_rule(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win.rule_chips["lighting"].setChecked(False)
    win.pos_edit.setPlainText("someone else entirely")
    win._reset_example()  # the Advanced tab's Reset-to-example button
    assert all(win.rule_state.values()) and all(chip.isChecked() for chip in win.rule_chips.values())
    assert win.pos_edit.toPlainText() == example_subject()
    assert win._composed_positive() == example_prompts("t5", win.canvas)[0]
    win.close()


def test_assistant_rewrite_flashes_the_prompt_boxes_then_clears(app, tmp_path, no_services, monkeypatch):
    spec = CharacterSpec("a tired soldier in his forties", "stocky build", "an olive shirt", "black", "")
    monkeypatch.setattr(app_window.LlmClient, "extract_spec", lambda self, text, previous=None: spec)
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.ready)
    win.chat_input.setText("a soldier")
    win._send_chat()
    assert wait_for(app, lambda: win.spec is not None)
    assert win.pos_edit.property("flash") is True and win.neg_edit.property("flash") is True  # brief cyan cue...
    assert wait_for(app, lambda: not win.pos_edit.property("flash"))  # ...self-clearing via QTimer, non-blocking
    assert win.pos_edit.toPlainText() == subject_from_spec(spec)  # the rewrite landed as subject text, not boilerplate
    win.close()


def test_app_progress_panel_shows_stage_and_checklist(app, tmp_path, no_services):
    from pipeline_installer.runtime.progress import ProgressTracker

    wf = json.loads(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"))
    tracker = ProgressTracker(wf, "p")
    tracker.handle({"type": "progress_state", "data": {"prompt_id": "p", "nodes": {"25": {"state": "running", "value": 12, "max": 35}}}})
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win.show()
    win._on_progress(tracker.snapshot())
    assert win.stage_label.text().startswith("Stage ") and "Drawing the character sheet" in win.stage_label.text()
    assert "step 12 of 35" in win.detail_label.text()
    assert win.checklist.text().count("<br>") == 11  # twelve stages listed
    assert win.bar.maximum() == 1000 and 0 < win.bar.value() < 1000
    win.close()


# -- live studio canvas: docked HUD, progressive preview, runs filmstrip --------------------------
def _png(path, color="white", size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def test_hud_is_hidden_between_runs_and_its_checklist_collapses(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    assert win.hud.isHidden()  # between runs the viewport owns the card; only a run shows the HUD
    win.hud.setVisible(True)
    assert win.checklist_body.isHidden()  # the checklist starts collapsed so the HUD stays slim
    win.hud_toggle.setChecked(True)
    assert not win.checklist_body.isHidden() and win.hud_toggle.text().startswith("\u25be")
    win.hud_toggle.setChecked(False)
    assert win.checklist_body.isHidden() and win.hud_toggle.text().startswith("\u25b8")
    win.close()


def test_docked_hud_updates_progress_without_blanking_the_preview(app, tmp_path, no_services):
    from pipeline_installer.runtime.progress import ProgressTracker

    wf = json.loads(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"))
    tracker = ProgressTracker(wf, "p")
    tracker.handle({"type": "progress_state", "data": {"prompt_id": "p", "nodes": {"25": {"state": "running", "value": 12, "max": 35}}}})
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    _png(tmp_path / "ComfyUI_00011_.png")
    win.image_view.set_image(QPixmap(str(tmp_path / "ComfyUI_00011_.png")))
    win.hud.setVisible(True)
    win._on_progress(tracker.snapshot())
    assert win.image_view.has_image()  # the old full-viewport blackout is gone: the canvas keeps its image
    assert win.stage_counter.text().endswith("of 12") and win.stage_label.text().startswith("Stage ")
    assert win.checklist.text().count("<br>") == 11 and win.checklist_body.isHidden()  # filled, still collapsed
    win.close()


def test_run_files_show_the_sheet_and_cutouts_live(app, tmp_path, no_services):
    out = tmp_path / "ComfyUI" / "output"
    paths = {
        "sheet": _png(out / "ComfyUI_00011_.png"),
        "front": _png(out / "ComfyUI_front_00011_.png", "red"),
        "left": _png(out / "ComfyUI_left_00011_.png", "green"),
        "back": _png(out / "ComfyUI_back_00011_.png", "blue"),
    }
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win.generating = True  # mid-run: the job saves files while the stages keep going
    win._on_run_files([paths["front"], paths["sheet"]])
    assert win.image_view.has_image() and win.cutout_views["front"].has_image()
    assert win.tab_buttons["sheet"].isChecked()  # the finished sheet takes over the viewport once per run
    win._on_run_files([paths["left"], paths["back"]])
    assert win.live_sheet == paths["sheet"] and set(win.cutout_files) == {"front", "left", "back"}
    assert all(win.cutout_views[view].has_image() for view in ("front", "left", "back"))
    win.close()


def test_history_strip_scans_off_thread_and_previews_a_past_run(app, tmp_path, no_services):
    out = tmp_path / "ComfyUI" / "output"
    _png(out / "ComfyUI_00011_.png")
    _png(out / "ComfyUI_front_00011_.png", "red")
    glb = out / "3d" / "ComfyUI_00011_.glb"
    glb.parent.mkdir(parents=True, exist_ok=True)
    glb.write_bytes(b"glTF")  # never parsed here: only opened or shown in the 3D stage
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    assert win.strip_body.isHidden()  # the filmstrip is compact by default
    win._scan_history()  # the scan runs on a worker thread; results arrive via _history_scanned
    assert wait_for(app, lambda: len(win.history_runs) == 1), "the output folder was not scanned"
    assert win.strip_count.text() == "1 recent" and len(win._history_cards) == 1
    group = win.history_runs[0]
    assert group.counter == 11 and group.badges == ["2D", "3D"]
    win._preview_history_run(group)
    assert win.preview_run is group and win.image_view.has_image()
    assert win.cutout_views["front"].has_image()
    assert win.open_sheet.isEnabled() and win.open_model.isEnabled()  # the sheet and the GLB are reachable
    win.close()


# -- assistant start-up: queue instead of failing -------------------------------------------------
SPEC = CharacterSpec("a tired soldier in his forties", "stocky build", "a fitted olive green shirt", "black", "")


@pytest.fixture()
def slow_llm(monkeypatch):
    """An assistant whose start-up blocks until the test releases it."""
    gate = threading.Event()
    starts = []
    monkeypatch.setattr(app_window.ServiceManager, "start_comfy", lambda self, timeout=0: None)
    monkeypatch.setattr(app_window.ServiceManager, "start_llm", lambda self, timeout=0: (starts.append(1), gate.wait(15)))
    monkeypatch.setattr(app_window.ServiceManager, "stop_all", lambda self: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    return gate, starts


def test_assistant_starts_at_launch_and_shows_state(app, tmp_path, slow_llm):
    gate, starts = slow_llm
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: starts)  # started without waiting for a first message
    assert win.llm_state == "starting" and "starting up" in win.llm_status.text()
    assert "Assistant: starting" in win.svc_label.text()
    gate.set()
    assert wait_for(app, lambda: win.llm_state == "ready")
    assert win.llm_status.text() == "Assistant ready." and "Assistant: ready" in win.svc_label.text()
    win.close()


def test_first_message_is_queued_until_assistant_is_ready(app, tmp_path, slow_llm, monkeypatch):
    gate, _ = slow_llm
    calls = []
    monkeypatch.setattr(app_window.LlmClient, "extract_spec", lambda self, text, previous=None: (calls.append(text), SPEC)[1])
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    win.chat_input.setText("a tired soldier")
    win._send_chat()
    assert win.chat_queue == [("a tired soldier", 0)] and not calls and win.spec is None
    assert "still starting up" in win.chat.toPlainText() and "Could not" not in win.chat.toPlainText()

    gate.set()
    assert wait_for(app, lambda: win.spec is not None)
    assert calls == ["a tired soldier"] and win.chat_queue == []
    assert "tired soldier" in win.pos_edit.toPlainText()
    win.close()


def test_several_queued_messages_run_in_order(app, tmp_path, slow_llm, monkeypatch):
    gate, _ = slow_llm
    calls = []
    monkeypatch.setattr(app_window.LlmClient, "extract_spec", lambda self, text, previous=None: (calls.append(text), SPEC)[1])
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    for t in ("one", "two", "three"):
        win.chat_input.setText(t)
        win._send_chat()
    gate.set()
    assert wait_for(app, lambda: len(calls) == 3)
    assert calls == ["one", "two", "three"]
    win.close()


def test_failed_start_reports_and_does_not_queue(app, tmp_path, monkeypatch):
    def boom(self, timeout=0):
        raise RuntimeError("model file missing")

    monkeypatch.setattr(app_window.ServiceManager, "start_comfy", lambda self, timeout=0: None)
    monkeypatch.setattr(app_window.ServiceManager, "start_llm", boom)
    monkeypatch.setattr(app_window.ServiceManager, "stop_all", lambda self: None)
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.llm_state == "failed")
    assert "model file missing" in win.chat.toPlainText() and "unavailable" in win.llm_status.text()
    win.chat_input.setText("hello")
    win._send_chat()
    assert win.chat_queue == [] and "not available" in win.chat.toPlainText()
    win.close()


def test_lost_connection_restarts_and_retries_once(app, tmp_path, no_services, monkeypatch):
    from pipeline_installer.runtime.llm import LlmError

    attempts, starts = [], []
    monkeypatch.setattr(app_window.ServiceManager, "start_llm", lambda self, timeout=0: starts.append(1))

    def flaky(self, text, previous=None):
        attempts.append(text)
        if len(attempts) == 1:
            raise LlmError("The language model did not respond: connection refused")
        return SPEC

    monkeypatch.setattr(app_window.LlmClient, "extract_spec", flaky)
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.llm_state == "ready")
    win.chat_input.setText("soldier")
    win._send_chat()
    assert wait_for(app, lambda: win.spec is not None)
    assert attempts == ["soldier", "soldier"] and len(starts) == 2
    assert "Restarting" in win.chat.toPlainText()
    win.close()


def test_unavailable_llm_retries_exactly_once_then_stops(app, tmp_path, no_services, monkeypatch):
    """A persistently dead server must not loop: one restart, one retry, then a visible final failure."""
    from pipeline_installer.runtime.llm import LlmError

    attempts, starts = [], []
    monkeypatch.setattr(app_window.ServiceManager, "start_llm", lambda self, timeout=0: (starts.append(1), None)[1])

    def dead(self, text, previous=None):
        attempts.append(text)
        raise LlmError("The language model did not respond: connection refused")

    monkeypatch.setattr(app_window.LlmClient, "extract_spec", dead)
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.llm_state == "ready")
    win.chat_input.setText("soldier")
    win._send_chat()
    # launch + one restart from the connection error; first attempt fails, retry fails, loop must stop there.
    assert wait_for(app, lambda: win.llm_state == "failed")
    assert attempts == ["soldier", "soldier"]  # exactly one retry, never more
    assert len(starts) == 2
    assert "connection refused" in win.chat.toPlainText()  # the real error detail is shown, not swallowed
    assert (tmp_path / "logs" / "llm.log").is_file() and "connection refused" in (tmp_path / "logs" / "llm.log").read_text(encoding="utf-8")
    win.close()


def test_http_error_does_not_restart_server_and_shows_status(app, tmp_path, monkeypatch):
    """4xx/5xx from /v1/chat/completions is a rejected request or a broken model, never a restart trigger."""
    from pipeline_installer.runtime.llm import LlmHttpError

    starts = []
    monkeypatch.setattr(app_window.ServiceManager, "start_comfy", lambda self, timeout=0: None)
    monkeypatch.setattr(app_window.ServiceManager, "start_llm", lambda self, timeout=0: (starts.append(1), None)[1])
    monkeypatch.setattr(app_window.ServiceManager, "stop_all", lambda self: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

    def bad_request(self, text, previous=None):
        raise LlmHttpError(400, "prompt too long")

    monkeypatch.setattr(app_window.LlmClient, "extract_spec", bad_request)
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.llm_state == "ready")
    win.chat_input.setText("soldier")
    win._send_chat()
    assert wait_for(app, lambda: "HTTP 400" in win.chat.toPlainText())
    assert len(starts) == 1 and win.llm_state == "ready"  # the server answered: no restart, dot stays truthful

    def server_error(self, text, previous=None):
        raise LlmHttpError(500, "internal error")

    monkeypatch.setattr(app_window.LlmClient, "extract_spec", server_error)
    win2 = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win2.llm_state == "ready")
    win2.chat_input.setText("soldier")
    win2._send_chat()
    assert wait_for(app, lambda: win2.llm_state == "failed")  # a 5xx is the server's own failure: not green
    assert "HTTP 500" in win2.chat.toPlainText() and "internal error" in win2.chat.toPlainText()
    assert len(starts) == 2  # two launches, zero restarts
    win.close()
    win2.close()


def test_llm_status_repolishes_only_on_change_and_chat_box_is_capped(app, tmp_path, no_services, monkeypatch):
    polished = []
    monkeypatch.setattr(app_window, "repolish", lambda widget: polished.append(widget.objectName()))
    win = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win.llm_state == "ready")
    before = len(polished)
    win._refresh_llm_status()  # same state again: no style change, so no redundant unpolish/polish
    assert len(polished) == before
    win.llm_state = "starting"
    win._refresh_llm_status()
    assert polished[-1] == "warn"  # a real change still repolishes
    win.close()

    win2 = app_window.MainWindow(make_cfg(tmp_path, True))
    assert wait_for(app, lambda: win2.llm_state == "ready")
    # Capped and no horizontal scrollbar: appending messages scrolls inside the box instead of
    # growing the tab page and toggling scrollbars (the layout jitter).
    assert 0 < win2.chat.minimumHeight() <= win2.chat.maximumHeight()
    assert win2.chat.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    win.close()
    win2.close()


# -- resolution choice ------------------------------------------------------------------------------
def test_large_is_greyed_out_when_the_card_cannot_take_it(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=15.9))
    assert win.res_buttons["standard"].isEnabled() and win.res_buttons["standard"].isChecked()
    assert not win.res_buttons["large"].isEnabled()
    assert "15.9".split(".")[0] in win.res_buttons["large"].toolTip() or "16" in win.res_buttons["large"].toolTip()
    win.res_buttons["large"].click()  # a disabled button cannot be selected
    assert win.resolution_key == "standard" and "1152x768 frame" in win._composed_positive()
    win.close()


def test_large_is_default_on_a_big_card_and_switching_updates_the_prompt(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert win.res_buttons["large"].isEnabled() and win.res_buttons["large"].isChecked()
    assert "1536x1024 frame" in win._composed_positive()
    win.res_buttons["standard"].setChecked(True)
    assert win.canvas == (1152, 768)
    assert "1152x768 frame" in win._composed_positive() and "1536x1024 frame" not in win._composed_positive()
    win.close()


def test_sdxl_large_is_off_with_a_reason(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0, model="sdxl", variant="standard"))
    assert not win.res_buttons["large"].isEnabled() and "megapixel" in win.res_buttons["large"].toolTip()
    assert win.resolution_key == "standard"
    win.close()


def test_generate_sends_the_chosen_size(app, tmp_path, no_services, monkeypatch):
    from pipeline_installer.runtime.orchestrator import RunResult

    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "text_to_3d_api.json").write_text(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"), encoding="utf-8")
    seen = {}

    def fake_run(url, workflow, pos, neg, out, seed, cancel, on_progress, resolution=None, **kw):
        seen["resolution"] = resolution
        return RunResult("p", {"25": 1}, [tmp_path / "m.glb"], [])

    monkeypatch.setattr(app_window, "run_pipeline", fake_run)
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert wait_for(app, lambda: win.ready)
    win.res_buttons["standard"].setChecked(True)
    win._generate()
    assert wait_for(app, lambda: "Done" in win.result_label.text())
    assert seen["resolution"] == (1152, 768)
    assert win.res_buttons["large"].isEnabled()  # options are restored afterwards
    win.close()


def test_failed_run_releases_the_run_controls_and_the_engine_status(app, tmp_path, no_services, monkeypatch):
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "text_to_3d_api.json").write_text(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"), encoding="utf-8")

    def boom(*args, **kwargs):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(app_window, "run_pipeline", boom)
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win._generate()
    assert "Image engine: generating" in win.svc_label.text()  # the top bar shows the run while it is in flight
    assert not win.prop_box.isEnabled() and not win.merge_box.isEnabled() and not win.wire_combo.isEnabled()
    assert wait_for(app, lambda: "Could not finish" in win.result_label.text())
    # _gen_err goes through _gen_done: the top bar returns to ready and every run-time lock is released
    assert "Image engine: ready" in win.svc_label.text()
    assert win.gen_btn.isEnabled() and win.prop_box.isEnabled() and win.merge_box.isEnabled() and win.wire_combo.isEnabled()
    assert win.cancel_btn.isHidden()
    win.close()


def _drag_joint(win, view, name, nx, ny):
    """Press a handle in the editor and drag it to panel-local (nx, ny), like the mouse would."""
    ed = win.skeleton_view
    ed.resize(630, 420)
    px, py = win.skeleton.view_points(view)[name]
    assert ed.press_at(ed.to_widget(view, px, py)), f"no handle for {name} in {view}"
    ed.drag_to(ed.to_widget(view, nx, ny))
    ed.release()


def test_proportion_controls_start_at_the_requested_defaults(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert (win.height_slider.minimum(), win.height_slider.maximum()) == (75, 105)
    assert win.height_spin.value() == 1.0 and win.height_slider.value() == 100
    assert (win.head_slider.minimum() / 2, win.head_slider.maximum() / 2) == (4.0, 9.0)
    assert win.head_slider.value() / 2 == 7.5 and win.head_preset_buttons[7.5].isChecked()
    assert win.wire_combo.currentData() == "large" and win.wire_combo.itemText(0).startswith("1536 \u00d7 1024")  # same " w × h " format as the sheet buttons
    assert (win.mult_slider.minimum(), win.mult_slider.maximum(), win.mult_slider.value()) == (85, 130, 115)
    assert [win.backend_combo.itemText(i) for i in range(2)] == ["Auto (Blender if found)", "Pure Python"]
    assert not win.merge_check.isChecked() and not win.mult_slider.isEnabled()
    assert win.skeleton.preset == "a_pose" and win.pose_preset_buttons["a_pose"].isChecked()
    assert win.symmetry_check.isChecked() and win.skeleton_view.symmetry
    assert win.tab_buttons["skeleton"].isChecked() and win.preview_stack.currentWidget() is win.skeleton_view.parentWidget()
    assert (win.skeleton.params.height_scale, win.skeleton.params.head_count) == (1.0, 7.5)
    win.close()


def test_inspector_tabs_keep_state_and_the_editor_wiring(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.height_spin.setValue(0.9)
    for tab in ("body", "pipeline", "concept"):  # every page stays alive in the stack: nothing resets on a switch
        win.inspector_buttons[tab].click()
        assert win.inspector_tab == tab
    assert win.height_spin.value() == 0.9 and win.pos_edit.toPlainText() and win.seed_edit.text() == ""
    assert win.inspector_stack.currentWidget() is win.inspector_stack.widget(0)
    _drag_joint(win, "front", "l_wrist", 0.80, 0.45)  # the skeleton editor's drag wiring is unaffected by the layout
    assert win.skeleton.view_points("front")["l_wrist"] == pytest.approx((0.80, 0.45))
    win.close()


def test_dragging_a_handle_updates_every_view_and_mirrors_with_symmetry(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    sk = win.skeleton
    _drag_joint(win, "front", "l_wrist", 0.80, 0.45)
    assert sk.view_points("front")["l_wrist"] == pytest.approx((0.80, 0.45))
    assert sk.view_points("front")["r_wrist"] == pytest.approx((0.20, 0.45))  # mirrored around the centerline
    assert sk.view_points("back")["l_wrist"] == pytest.approx((0.20, 0.45))  # the back view mirrors the front
    assert sk.view_points("side")["l_wrist"][1] == pytest.approx(0.45)  # height is shared with the side view

    z_before = sk.points["l_wrist"][2]
    _drag_joint(win, "back", "r_ankle", 0.30, 0.90)
    assert sk.points["r_ankle"][0] == pytest.approx(0.70) and sk.points["l_ankle"][0] == pytest.approx(0.30)
    assert sk.view_points("front")["r_ankle"][1] == pytest.approx(0.90)
    assert sk.points["l_wrist"][2] == z_before
    win.close()


def test_side_view_drag_changes_depth_but_not_the_front_or_back_silhouette(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    front = dict(win.skeleton.view_points("front"))
    back = dict(win.skeleton.view_points("back"))
    _drag_joint(win, "side", "l_knee", 0.40, win.skeleton.points["l_knee"][1])
    assert win.skeleton.view_points("side")["l_knee"][0] == pytest.approx(0.40)
    assert win.skeleton.points["r_knee"][2] == pytest.approx(0.40)
    def flat(points):
        return [v for name in sorted(points) for v in points[name]]

    assert flat(win.skeleton.view_points("front")) == pytest.approx(flat(front))
    assert flat(win.skeleton.view_points("back")) == pytest.approx(flat(back))
    win.close()


def test_symmetry_toggle_lets_the_sides_move_independently(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.symmetry_check.setChecked(False)
    assert not win.skeleton_view.symmetry
    right = list(win.skeleton.points["r_wrist"])
    _drag_joint(win, "front", "l_wrist", 0.80, 0.45)
    assert win.skeleton.points["r_wrist"] == right
    win.close()


def test_hovering_a_handle_names_the_joint_in_the_status_bar(app, tmp_path, no_services):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.show()  # QTest only delivers mouse events to visible widgets
    app.processEvents()
    ed = win.skeleton_view
    px, py = win.skeleton.view_points("front")["l_shoulder"]
    pos = ed.to_widget("front", px, py).toPoint()
    QTest.mouseMove(ed, pos)
    assert win.statusBar().currentMessage() == "L_Shoulder  \u00b7  Front view" and ed.toolTip() == win.statusBar().currentMessage()
    QTest.mouseMove(ed, ed.to_widget("front", 0.02, 0.03).toPoint())
    assert win.statusBar().currentMessage() == ""

    QTest.mousePress(ed, Qt.LeftButton, pos=pos)  # a real press / move / release drag
    QTest.mouseMove(ed, ed.to_widget("front", px, py - 0.05).toPoint())
    QTest.mouseRelease(ed, Qt.LeftButton, pos=ed.to_widget("front", px, py - 0.05).toPoint())
    assert win.skeleton.points["l_shoulder"][1] == pytest.approx(py - 0.05, abs=0.004)
    win.close()


def test_editor_paints_the_openpose_colours(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    ed = win.skeleton_view
    ed.resize(630, 420)
    image = ed.grab().toImage()
    colours = {image.pixelColor(x, y).getRgb()[:3] for x in range(0, image.width(), 2) for y in range(0, image.height(), 2)}
    assert (255, 0, 0) in colours or any(c[0] > 240 and c[1] < 20 and c[2] < 20 for c in colours)
    win.close()


def test_pose_presets_and_reset_to_proportional(app, tmp_path, no_services):
    from pipeline_installer.runtime.skeleton import Skeleton

    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.pose_preset_buttons["t_pose"].click()
    p = win.skeleton.points
    assert win.skeleton.preset == "t_pose" and win.pose_preset_buttons["t_pose"].isChecked() and not win.pose_preset_buttons["a_pose"].isChecked()
    assert p["l_wrist"][1] == p["l_elbow"][1] == p["l_shoulder"][1]  # arms straight out
    _drag_joint(win, "front", "l_wrist", 0.9, 0.5)
    win.reset_pose_btn.click()
    assert win.skeleton.points == Skeleton.from_params(win._pose_params(), "t_pose").points
    win.pose_preset_buttons["a_pose"].click()
    assert win.skeleton.points == Skeleton.from_params(win._pose_params(), "a_pose").points
    win.pose_preset_buttons["heroic"].click()
    assert win.skeleton.points != Skeleton.from_params(win._pose_params(), "a_pose").points
    win.close()


def test_sliders_reshape_the_skeleton_and_keep_manual_edits(app, tmp_path, no_services):
    from pipeline_installer.runtime.skeleton import Skeleton

    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    _drag_joint(win, "front", "l_wrist", 0.75, 0.50)
    edited = list(win.skeleton.points["l_wrist"])
    base_before = Skeleton.from_params(win._pose_params()).points["l_wrist"]
    win.head_preset_buttons[6.5].click()
    win.height_spin.setValue(0.9)
    assert (win.skeleton.params.head_count, win.skeleton.params.height_scale) == (6.5, 0.9)
    base_after = Skeleton.from_params(win._pose_params()).points
    moved = win.skeleton.points["l_wrist"]
    for i in range(3):  # the drag stays an offset from the (moving) baseline
        assert moved[i] - base_after["l_wrist"][i] == pytest.approx(edited[i] - base_before[i], abs=1e-9)
    assert win.skeleton.points["l_ankle"] == pytest.approx(base_after["l_ankle"])  # untouched joints follow the baseline
    win.close()


def test_values_are_shown_live_while_a_joint_is_dragged(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert win.joint_readout.text() == app_window.JOINT_READOUT_HINT
    assert "7.5 heads tall" in win.measure_readout.text() and "shoulder:hip" in win.measure_readout.text()

    ed = win.skeleton_view
    ed.resize(630, 420)
    px, py = win.skeleton.view_points("front")["l_wrist"]
    ed.hover_at(ed.to_widget("front", px, py))
    assert win.joint_readout.text().startswith("L_Wrist  \u00b7  Front")  # hovering already shows the numbers
    ed.press_at(ed.to_widget("front", px, py))
    before = win.measure_readout.text()
    ed.drag_to(ed.to_widget("front", 0.90, 0.40))
    x, y, z = win.skeleton.points["l_wrist"]
    text = win.joint_readout.text()
    assert f"x {x:.3f}" in text and f"y {y:.3f}" in text and f"z {z:.3f}" in text
    assert f"{0.9 * 1536 / 3:.0f}, {0.40 * 1024:.0f} px" in text  # where it lands in the exported strip
    assert win.measure_readout.text() != before  # the proportions follow the drag
    ed.release()
    ed.hover_at(ed.to_widget("front", 0.02, 0.97))
    assert win.joint_readout.text() == app_window.JOINT_READOUT_HINT
    win.close()


def test_kibbe_dropdown_loads_the_type_into_the_editor(app, tmp_path, no_services):
    from pipeline_installer.runtime.skeleton import KIBBE, Skeleton, frame_params

    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    combo = win.kibbe_combo
    keys = [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i) is not None]
    assert keys == [""] + list(KIBBE) and len(KIBBE) == 13
    assert combo.currentData() == "" and win.kibbe_note.isHidden()

    for key, kibbe in KIBBE.items():
        combo.setCurrentIndex(combo.findData(key))
        sk = win.skeleton
        assert sk.frame == key
        # the sliders take the type's values, so everything the user sees is what the skeleton is built from
        assert (win.height_spin.value(), win._head_count()) == (kibbe.height_scale, kibbe.head_count)
        assert (sk.params.shoulder_width, sk.params.hip_width) == (kibbe.shoulder_width, kibbe.hip_width)
        assert sk.points == Skeleton.from_params(sk.params, "a_pose", key).points
        assert kibbe.family in win.kibbe_note.text() and not win.kibbe_note.isHidden()

    combo.setCurrentIndex(0)
    assert win.skeleton.frame == "" and win.skeleton.params.shoulder_width == 1.0 and win.kibbe_note.isHidden()
    win.close()


def test_kibbe_type_keeps_the_pose_preset_and_follows_the_sliders(app, tmp_path, no_services):
    from pipeline_installer.runtime.skeleton import Skeleton

    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.pose_preset_buttons["t_pose"].click()
    win.kibbe_combo.setCurrentIndex(win.kibbe_combo.findData("FN"))
    assert win.skeleton.preset == "t_pose" and win.pose_preset_buttons["t_pose"].isChecked()
    win.height_spin.setValue(0.9)
    assert win.skeleton.frame == "FN" and win.skeleton.params.height_scale == 0.9
    expected = Skeleton.from_params(win.skeleton.params, "t_pose", "FN").points
    for name, point in win.skeleton.points.items():
        assert point == pytest.approx(expected[name], abs=1e-9), name
    win.reset_pose_btn.click()
    assert win.skeleton.frame == "FN"  # Reset to proportional keeps the chosen type
    win.close()


def test_the_assistant_replaces_a_chosen_kibbe_type(app, tmp_path, no_services):
    from pipeline_installer.runtime.prompts import PoseParams

    win = app_window.MainWindow(make_cfg(tmp_path, True, vram=24.0))
    win.kibbe_combo.setCurrentIndex(win.kibbe_combo.findData("R"))
    win._chat_ok(CharacterSpec("a man", "broad", "a coat", "black", "", PoseParams(height_scale=1.0, head_count=8.0, shoulder_width=1.3)))
    assert win.skeleton.frame == "" and win.kibbe_combo.currentData() == "" and win.skeleton.params.shoulder_width == 1.3
    win.close()


def test_kibbe_type_survives_save_load_and_restart(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.kibbe_combo.setCurrentIndex(win.kibbe_combo.findData("SG"))
    path = tmp_path / "sg.json"
    win._save_skeleton_to(path)
    win.kibbe_combo.setCurrentIndex(win.kibbe_combo.findData("D"))
    win._load_skeleton_from(path)
    assert win.skeleton.frame == "SG" and win.kibbe_combo.currentData() == "SG"
    cfg = make_cfg(tmp_path, False, vram=24.0)
    cfg.proportions = {"skeleton": win.skeleton.to_dict()}
    win.close()
    again = app_window.MainWindow(cfg)
    assert again.skeleton.frame == "SG" and again.kibbe_combo.currentData() == "SG"
    again.close()


def test_save_and_load_skeleton_json(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    win.height_spin.setValue(0.85)
    win.pose_preset_buttons["heroic"].click()
    _drag_joint(win, "side", "nose", 0.30, 0.10)
    path = tmp_path / "pose.json"
    win._save_skeleton_to(path)
    saved = win.skeleton.to_dict()

    win.pose_preset_buttons["a_pose"].click()
    win.height_spin.setValue(1.0)
    win._load_skeleton_from(path)
    assert win.skeleton.to_dict() == saved and win.skeleton.preset == "heroic"
    assert win.height_spin.value() == 0.85 and win.pose_preset_buttons["heroic"].isChecked()
    assert win.skeleton_view.skeleton is win.skeleton

    path.write_text("{not json", encoding="utf-8")
    win._load_skeleton_from(path)  # a bad file is refused and nothing changes
    assert win.skeleton.to_dict() == saved
    win.close()


def test_wireframe_resolution_follows_what_the_model_supports(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0, model="sdxl", variant="standard"))
    assert win.wire_combo.currentData() == "standard"
    assert not win.wire_combo.model().item(win.wire_combo.findData("large")).isEnabled()
    win.close()


def test_assistant_body_parameters_move_the_controls(app, tmp_path, no_services):
    from pipeline_installer.runtime.prompts import PoseParams

    win = app_window.MainWindow(make_cfg(tmp_path, True, vram=24.0))
    win._chat_ok(CharacterSpec("a girl", "small", "a dress", "black", "", PoseParams(height_scale=0.5, head_count=6.0, shoulder_width=0.8)))
    assert win.height_spin.value() == 0.75 and win.head_slider.value() == 12
    pose = win._pose_params()
    assert (pose.height_scale, pose.head_count, pose.shoulder_width) == (0.75, 6.0, 0.8)  # other body values are kept
    win.close()


def test_generate_renders_the_skeleton_then_passes_everything_through_and_remembers_it(app, tmp_path, no_services, monkeypatch):
    import sys

    from PIL import Image

    from pipeline_installer.runtime.orchestrator import RunResult

    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "text_to_3d_api.json").write_text(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"), encoding="utf-8")
    seen = {}

    def fake_run(url, workflow, pos, neg, out, seed, cancel, on_progress, resolution=None, **kw):
        strip, meta = kw["wireframe_files"]  # already on disk when the pipeline starts
        with Image.open(strip) as im:
            seen["strip"] = (strip.name, im.size, im.mode)
        seen["meta_exists"] = meta.is_file()
        seen.update(kw, resolution=resolution)
        return RunResult("p", {"25": 1}, [tmp_path / "body.glb"], [], merged_glb_files=[tmp_path / "merged.glb"], merge_backend="python")

    monkeypatch.setattr(app_window, "run_pipeline", fake_run)
    torch_loaded = "torch" in sys.modules
    cfg = make_cfg(tmp_path, False, vram=24.0)
    win = app_window.MainWindow(cfg)
    assert wait_for(app, lambda: win.ready)
    win.height_spin.setValue(0.9)
    win.head_preset_buttons[8.5].click()
    _drag_joint(win, "front", "l_wrist", 0.8, 0.45)
    win.merge_check.setChecked(True)
    win.mult_slider.setValue(95)
    win.backend_combo.setCurrentIndex(1)
    edited = win.skeleton.to_dict()
    win._generate()  # the one and only button: no separate wireframe export step exists
    assert not win.prop_box.isEnabled()  # locked while a run is in flight
    assert wait_for(app, lambda: "Done" in win.result_label.text())
    assert win.prop_box.isEnabled() and "merged.glb" in win.result_label.text() and "python" in win.result_label.text()
    assert ("torch" in sys.modules) == torch_loaded

    assert seen["strip"] == ("3view_wireframe_1536x1024.png", (1536, 1024), "RGB") and seen["meta_exists"]
    assert seen["wireframe_files"][0].parent == tmp_path / "ComfyUI" / "input"
    pose = seen["pose_params"]
    assert (pose.height_scale, pose.head_count) == (0.9, 8.5)
    assert seen["resolution"] == (1536, 1024)
    assert seen["run_head_pass"] is True and seen["merge_head"] is True and seen["force_python_merge"] is True
    assert seen["head_scale_multiplier"] == 0.95

    saved = json.loads((tmp_path / "install.json").read_text(encoding="utf-8"))["proportions"]
    assert saved.pop("skeleton") == edited
    assert saved == {"height_scale": 0.9, "head_count": 8.5, "resolution": "large", "head_scale_multiplier": 0.95,
                     "merge_head": True, "force_python_merge": True, "symmetry": True}
    win.close()

    again = app_window.MainWindow(InstallConfig.load(tmp_path))  # a fresh start brings the pose and settings back
    assert (again.height_spin.value(), again._head_count(), again.resolution_key) == (0.9, 8.5, "large")
    assert again.skeleton.to_dict() == edited and again.skeleton_view.skeleton is again.skeleton
    assert again.merge_check.isChecked() and again.mult_slider.value() == 95 and again.backend_combo.currentIndex() == 1
    assert again.mult_slider.isEnabled()
    again.close()


def test_a_smaller_sheet_gets_an_exact_1152x768_strip(app, tmp_path, no_services, monkeypatch):
    from PIL import Image

    from pipeline_installer.runtime.orchestrator import RunResult

    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "text_to_3d_api.json").write_text(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"), encoding="utf-8")
    seen = {}

    def fake_run(url, workflow, pos, neg, out, seed, cancel, on_progress, resolution=None, **kw):
        with Image.open(kw["wireframe_files"][0]) as im:
            seen.update(name=kw["wireframe_files"][0].name, size=im.size, resolution=resolution)
        return RunResult("p", {"25": 1}, [tmp_path / "m.glb"], [])

    monkeypatch.setattr(app_window, "run_pipeline", fake_run)
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert wait_for(app, lambda: win.ready)
    win.wire_combo.setCurrentIndex(win.wire_combo.findData("standard"))
    assert win.resolution_key == "standard" and win.canvas == (1152, 768) and win.res_buttons["standard"].isChecked()
    win._generate()
    assert wait_for(app, lambda: "Done" in win.result_label.text())
    assert seen == {"name": "3view_wireframe_1152x768.png", "size": (1152, 768), "resolution": (1152, 768)}
    win.res_buttons["large"].setChecked(True)
    assert win.wire_combo.currentData() == "large"
    win.close()


def test_defaults_run_the_normal_pipeline_without_a_merge(app, tmp_path, no_services, monkeypatch):
    from pipeline_installer.runtime.orchestrator import RunResult

    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "text_to_3d_api.json").write_text(assets_path("workflows", "chroma.json").read_text(encoding="utf-8"), encoding="utf-8")
    seen = {}

    def fake_run(url, workflow, pos, neg, out, seed, cancel, on_progress, resolution=None, **kw):
        seen.update(kw)
        return RunResult("p", {"25": 1}, [tmp_path / "m.glb"], [])

    monkeypatch.setattr(app_window, "run_pipeline", fake_run)
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert wait_for(app, lambda: win.ready)
    win._generate()
    assert wait_for(app, lambda: "Done" in win.result_label.text())
    assert (seen["pose_params"].height_scale, seen["pose_params"].head_count) == (1.0, 7.5)
    assert seen["merge_head"] is False and seen["run_head_pass"] is False
    assert seen["head_scale_multiplier"] == 1.15 and seen["force_python_merge"] is False
    win.close()


def test_garbage_in_saved_settings_falls_back_to_defaults(app, tmp_path, no_services):
    cfg = make_cfg(tmp_path, False, vram=24.0)
    cfg.proportions = {"height_scale": "tall", "head_count": 99, "resolution": ["x"], "merge_head": "yes",
                       "skeleton": {"keypoints": {"nose": {"x": "left"}}}}
    win = app_window.MainWindow(cfg)
    assert win.height_spin.value() == 1.0 and win._head_count() == 9.0
    assert win.resolution_key == "large" and not win.merge_check.isChecked()
    assert win.skeleton.preset == "a_pose" and win.skeleton.params.head_count == 9.0  # a broken pose is rebuilt from the sliders
    win.close()


def test_titles_use_the_new_name(app, tmp_path, no_services):
    assert app_window.APP_TITLE == "Eidolon"
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert win.windowTitle() == "Eidolon"
    win.close()
    state = WizardState(Manifest.load(), "amd-24")
    wiz = WizardWindow(state)
    assert wiz.windowTitle().startswith("Eidolon Setup")
    wiz.close()


# -- switching image models -------------------------------------------------------------------------
def open_dialog(win, cfg, total):
    from pipeline_installer.gui.model_dialog import ModelDialog

    dlg = ModelDialog(cfg, win.manifest, total)
    dlg.switched.connect(win._model_switched)
    return dlg


def test_model_dialog_greys_out_models_that_do_not_fit(app, tmp_path, no_services, monkeypatch):
    from pipeline_installer.gui.model_dialog import ModelDialog

    manifest = Manifest.load()
    monkeypatch.setitem(manifest.image_models["chroma"], "min_total_vram_gb", 20)
    cfg = make_cfg(tmp_path, False, vram=16.0)
    dlg = ModelDialog(cfg, manifest, 16.0)
    assert not dlg.buttons[("chroma", "uncanny")].isEnabled() and not dlg.buttons[("chroma", "base")].isEnabled()
    assert dlg.buttons[("zimage", "standard")].isEnabled() and dlg.buttons[("sdxl", "uncensored")].isEnabled()
    assert dlg.buttons[("zimage", "standard")].text() == "Install and use"
    dlg.close()


def test_dialog_marks_the_model_in_use(app, tmp_path, no_services):
    from pipeline_installer.gui.model_dialog import ModelDialog

    dlg = ModelDialog(make_cfg(tmp_path, False), Manifest.load(), 24.0)
    assert dlg.buttons[("chroma", "uncanny")].text() == "In use" and not dlg.buttons[("chroma", "uncanny")].isEnabled()
    assert dlg.buttons[("chroma", "base")].isEnabled()
    dlg.close()


def test_install_and_switch_model_updates_the_app(app, tmp_path, no_services, fake_downloads, monkeypatch):
    from pipeline_installer.runtime.prompts import example_prompts

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    cfg = make_cfg(tmp_path, False, vram=24.0)
    win = app_window.MainWindow(cfg)
    assert wait_for(app, lambda: win.ready)
    assert win.resolution_key == "large" and win.neg_note.isHidden()

    dlg = open_dialog(win, cfg, 24.0)
    dlg.buttons[("sdxl", "standard")].click()
    assert dlg.busy
    assert wait_for(app, lambda: not dlg.busy)

    assert (cfg.image_model, cfg.variant, cfg.prompt_style) == ("sdxl", "standard", "sdxl")
    assert "sd_xl_base_1.0.safetensors" in fake_downloads
    assert "Stable Diffusion XL" in win.model_btn.text()
    # The subject is re-seeded for the new style; with every rule on the composed prompt still
    # equals the full example prompt byte for byte.
    assert win._composed_positive() == example_prompts("sdxl", win.canvas)[0]
    assert win.resolution_key == "standard" and not win.res_buttons["large"].isEnabled()  # SDXL cannot do the large sheet
    assert dlg.buttons[("sdxl", "standard")].text() == "In use" and "Done" in dlg.message.text()
    assert json.loads(cfg.workflow_path.read_text(encoding="utf-8"))["21"]["inputs"]["ckpt_name"] == "sd_xl_base_1.0.safetensors"
    dlg.close()

    # An already-installed model switches without a download, and the prompt's frame size follows the sheet size.
    for fid in win.manifest.model_file_ids("zimage", "standard"):
        (tmp_path / win.manifest.file(fid).dest).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / win.manifest.file(fid).dest).write_bytes(b"x")
    dlg = open_dialog(win, cfg, 24.0)
    assert dlg.buttons[("zimage", "standard")].text() == "Use"
    dlg.buttons[("zimage", "standard")].click()
    assert wait_for(app, lambda: not dlg.busy)
    assert not win.neg_note.isHidden() and win.res_buttons["large"].isEnabled()
    assert "1152x768 frame" in win._composed_positive()
    dlg.close()
    win.close()


def test_declined_download_changes_nothing(app, tmp_path, no_services, fake_downloads, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    cfg = make_cfg(tmp_path, False)
    win = app_window.MainWindow(cfg)
    dlg = open_dialog(win, cfg, 24.0)
    dlg.buttons[("sdxl", "standard")].click()
    assert not dlg.busy and fake_downloads == [] and cfg.image_model == "chroma"
    dlg.close()
    win.close()


def test_models_cannot_be_switched_while_generating(app, tmp_path, no_services, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a))
    opened = []
    monkeypatch.setattr(app_window, "ModelDialog", lambda *a, **k: opened.append(1))
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    win.generating = True
    win._open_models()
    assert shown and not opened
    win.close()


# -- Pass 5: header telemetry, slider resets, viewport drops -------------------------------------------------
def test_vram_pill_polls_off_thread_degrades_and_stops_on_close(app, tmp_path, no_services, monkeypatch):
    seen = []

    def fake_stats(url):
        seen.append(url)
        return (3.2, 20.0)

    monkeypatch.setattr(app_window, "vram_stats", fake_stats)
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    # Fixed-size pill: live updates can never shove svc_label / model_btn / ••• sideways.
    assert 0 < win.vram_pill.minimumWidth() == win.vram_pill.maximumWidth()
    assert win.svc_label.minimumWidth() == 310  # the Pass 3.5 reserved width is preserved

    win._vram_timer.stop()  # manual control: no background ticks during these assertions
    win._poll_vram()  # the read runs on a worker thread; results arrive via _vram_polled
    assert wait_for(app, lambda: win.vram_pill._used == 3.2 and win.vram_pill._total == 20.0)
    assert seen == [win.cfg.comfy_url]  # the configured ComfyUI endpoint is read, nothing else
    assert "3.2 GB of 20 GB" in win.vram_pill.toolTip()

    # Degraded state: unreadable stats fall back to a subtle "VRAM: —" without throwing or logging noise.
    monkeypatch.setattr(app_window, "vram_stats", lambda url: None)
    win._poll_vram()
    assert wait_for(app, lambda: win.vram_pill._used is None and win.vram_pill._total is None)
    assert "could not be read" in win.vram_pill.toolTip()

    # The heartbeat runs while the window is open and stops cleanly on close.
    win._vram_timer.start()
    assert win._vram_timer.isActive()
    win.close()
    assert not win._vram_timer.isActive()


def test_header_fits_at_1280_pixels_with_glyph_and_pill(app, tmp_path, no_services):
    from pipeline_installer.gui.widgets import BrandGlyph, VramPill

    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    header = win.findChild(QFrame, "header")
    assert header is not None
    assert len(header.findChildren(BrandGlyph)) == 1 and len(header.findChildren(VramPill)) == 1
    win.resize(1280, 840)
    app.processEvents()
    assert header.sizeHint().width() <= 1280  # no clipping or wrapping at a common laptop width
    win.close()


def test_slider_double_click_resets_to_documented_defaults(app, tmp_path, no_services):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert wait_for(app, lambda: win.ready)
    win.show()  # QTest only delivers mouse events to visible widgets
    app.processEvents()
    # Move away from the documented defaults first.
    win.height_spin.setValue(0.9)
    win.head_preset_buttons[6.5].click()
    assert win.height_slider.value() == 90 and win._head_count() == 6.5

    QTest.mouseDClick(win.height_slider, Qt.LeftButton)
    assert win.height_slider.value() == 100 and win.height_spin.value() == 1.0  # PROPORTION_DEFAULTS["height_scale"]
    QTest.mouseDClick(win.head_slider, Qt.LeftButton)
    assert win._head_count() == 7.5 and win.head_preset_buttons[7.5].isChecked()  # PROPORTION_DEFAULTS["head_count"]

    # Normal clicking still moves the handle, and the new values persist through the usual save path.
    rect = win.height_slider.rect()
    QTest.mouseClick(win.height_slider, Qt.LeftButton, pos=QPoint(rect.width() // 4, rect.height() // 2))
    assert win.height_slider.value() != 100
    win._save_proportions()
    saved = json.loads((tmp_path / "install.json").read_text(encoding="utf-8"))["proportions"]
    assert saved["height_scale"] == pytest.approx(win.height_spin.value()) and saved["head_count"] == 7.5
    win.close()


def test_drop_png_previews_on_the_sheet_tab_and_is_ignored_while_generating(app, tmp_path, no_services):
    png = _png(tmp_path / "dropped.png", "red")
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win.tab_buttons["skeleton"].setChecked(True)  # start on a different tab
    win._drop_files([png])
    assert win.image_view.has_image() and win.live_sheet == png
    assert win.tab_buttons["sheet"].isChecked()  # the drop previews on the Character sheet tab

    # While a run is in flight a drop is ignored safely: it cannot clobber the live preview.
    win.image_view.set_image(None)
    win.live_sheet = None
    win.generating = True
    win._drop_files([png])
    assert not win.image_view.has_image() and win.live_sheet is None
    win.close()


def test_drop_glb_loads_the_model_and_bad_paths_are_skipped(app, tmp_path, no_services, monkeypatch):
    glb = tmp_path / "dropped.glb"
    glb.write_bytes(b"glTF")
    loaded = []
    monkeypatch.setattr(app_window.MainWindow, "_load_model", lambda self, path: loaded.append(path))
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win._drop_files([glb, tmp_path / "missing.glb", tmp_path / "notes.txt"])
    assert loaded == [glb]  # the GLB loads via _load_model; a missing file and other types are skipped

    win.generating = True
    win._drop_files([glb])
    assert loaded == [glb]  # ignored while a run is in flight
    win.close()


def test_preview_stack_delivers_dropped_urls_to_the_window(app, tmp_path, no_services):
    from PySide6.QtGui import QDragEnterEvent, QDropEvent

    png = _png(tmp_path / "dropped.png")
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(png)), QUrl("https://example.com/remote.png")])  # the remote URL is ignored
    # Qt delivers a Drop only to a widget that accepted its DragEnter, so send the real sequence.
    QApplication.sendEvent(win.preview_stack, QDragEnterEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    QApplication.sendEvent(win.preview_stack, QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    assert win.image_view.has_image() and win.live_sheet == png and win.tab_buttons["sheet"].isChecked()
    win.close()


# -- Pass 6: the first-class 3D tab, viewport controls, Raw / Merged switching -------------------------
def test_3d_tab_is_first_class_and_skeleton_stays_the_initial_tab(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    # The 3D tab sits beside the others; Skeleton remains the initial checked tab (Pass 1A invariant).
    assert list(win.tab_buttons) == ["skeleton", "sheet", "cutouts", "model"]
    assert win.tab_buttons["model"].text() == "3D"
    assert win.tab_buttons["skeleton"].isChecked() and win.preview_tab == "skeleton"
    assert win.preview_stack.count() == 4 and win.preview_stack.widget(3) is win.model_page
    assert win.preview_stack.currentWidget() is win.skeleton_view.parentWidget()
    # The control bar lives inside the 3D page: camera reset, turntable on by default, three shading
    # modes with Lit checked, and the mesh switch hidden until a run offers more than one mesh.
    assert win.model_reset_btn.text() == "Reset camera"
    assert win.turntable_btn.isCheckable() and win.turntable_btn.isChecked()
    assert list(win.shading_buttons) == ["lit", "clay", "wireframe"] and win.shading_buttons["lit"].isChecked()
    assert all(btn.isHidden() for btn in win.model_variant_buttons.values())  # no run yet: nothing to switch
    # Switching to the 3D tab shows its page inside the shared stack.
    win.tab_buttons["model"].click()
    assert win.preview_tab == "model" and win.preview_stack.currentWidget() is win.model_page
    win.close()


def test_glb_drop_and_filmstrip_clicks_reveal_the_3d_tab(app, tmp_path, no_services, monkeypatch):
    loaded = []
    monkeypatch.setattr(app_window.MainWindow, "_load_model", lambda self, path: loaded.append(path))
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)

    # A dropped .glb loads via _load_model and reveals the 3D tab.
    glb = tmp_path / "dropped.glb"
    glb.write_bytes(b"glTF")
    win.tab_buttons["skeleton"].setChecked(True)
    win._drop_files([glb])
    assert loaded == [glb] and win.tab_buttons["model"].isChecked()
    assert win.preview_stack.currentWidget() is win.model_page

    # A filmstrip click on a run that has a mesh focuses the 3D tab.
    body = tmp_path / "ComfyUI" / "output" / "3d" / "ComfyUI_00021_.glb"
    body.parent.mkdir(parents=True, exist_ok=True)
    body.write_bytes(b"glTF")
    group = app_window.RunGroup(counter=21, files=[body])
    win.tab_buttons["sheet"].setChecked(True)
    win._preview_history_run(group)
    assert win.preview_run is group and loaded == [glb, body]
    assert win.tab_buttons["model"].isChecked()

    # A run with only images keeps the sheet-first behaviour: the 3D tab is not forced.
    sheet = _png(tmp_path / "ComfyUI" / "output" / "ComfyUI_00022_.png")
    image_only = app_window.RunGroup(counter=22, files=[sheet])
    win.tab_buttons["model"].setChecked(True)
    win._preview_history_run(image_only)
    assert win.preview_run is image_only and loaded == [glb, body]  # no mesh: nothing loads
    assert win.tab_buttons["sheet"].isChecked() and not win.tab_buttons["model"].isChecked()
    win.close()


def test_raw_and_merged_switching_only_offered_when_a_run_has_several_meshes(app, tmp_path, no_services, monkeypatch):
    loaded = []
    monkeypatch.setattr(app_window.MainWindow, "_load_model", lambda self, path: loaded.append(path))
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)

    out = tmp_path / "ComfyUI" / "output"
    raw = out / "ComfyUI_00012_.glb"
    merged = out / "ComfyUI_merged_blender_00012_.glb"
    head = out / "3d" / "ComfyUI_head_00012_.glb"
    for path in (raw, merged, head):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"glTF")

    # A run with raw + merged: the switch appears and merged (the primary mesh) is selected first.
    group = app_window.RunGroup(counter=12, files=[raw, merged])
    win._preview_history_run(group)
    assert loaded == [merged]  # _primary_glb prefers the merged mesh
    assert not win.model_variant_buttons["raw"].isHidden() and not win.model_variant_buttons["merged"].isHidden()
    assert win.model_variant_buttons["head"].isHidden()  # this run has no head pass
    assert win.model_variant_buttons["merged"].isChecked()

    # Switching to Raw reloads the viewport with the raw mesh; re-clicking it changes nothing.
    win.model_variant_buttons["raw"].click()
    assert loaded == [merged, raw] and win._model_variant_current == "raw"
    win.model_variant_buttons["raw"].click()
    assert loaded == [merged, raw]

    # The footer's "Open 3D model" follows the variant shown in the viewport.
    assert win._current_glb() == raw

    # A head mesh joins the switch when the run has one; a single-mesh run hides it entirely.
    trio = app_window.RunGroup(counter=12, files=[raw, merged, head])
    win._preview_history_run(trio)
    assert not win.model_variant_buttons["head"].isHidden() and loaded == [merged, raw, merged]
    solo = app_window.RunGroup(counter=13, files=[raw])
    win._preview_history_run(solo)
    assert all(btn.isHidden() for btn in win.model_variant_buttons.values())
    assert win._model_variant_current == "raw" and win._current_glb() == raw
    win.close()


def test_model_view_shading_fallback_turntable_and_camera_reset(app):
    from pipeline_installer.gui import model_view as mv_mod

    view = mv_mod.ModelView()
    assert view.shading() == "lit"
    view.set_shading("clay")
    assert view.shading() == "clay"
    view.set_shading("wireframe")
    assert view.shading() == "wireframe"
    view.set_shading("not-a-mode")  # an unknown name falls back to the default lit look
    assert view.shading() == "lit"

    # Turntable: a paused viewport does not spin; a spinning one advances by the fixed step.
    yaw = view.yaw
    view.set_spinning(False)
    view._tick()
    assert view.yaw == yaw and not view.is_spinning()
    view.set_spinning(True)
    view._timer.start()  # stand in for a visible tab
    view._tick()
    assert view.yaw == (yaw + mv_mod.SPIN_DEG_PER_TICK) % 360.0
    view.hideEvent(QHideEvent())  # the tab went away: the timer must stop with it
    assert not view._timer.isActive()
    view.set_spinning(False)
    assert not view._timer.isActive()

    # The camera reset restores the default angle (the same action as the double-click).
    view.yaw, view.pitch, view.zoom = 200.0, -40.0, 2.5
    view.reset_camera()
    assert (view.yaw, view.pitch, view.zoom) == (mv_mod.DEFAULT_YAW, mv_mod.DEFAULT_PITCH, 1.0)


def test_3d_controls_drive_the_viewport_and_stop_on_close(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False))
    assert wait_for(app, lambda: win.ready)
    win._model_loaded(object())  # the lazy ModelView appears with the first mesh (never parsed here)
    view = win.model_view
    assert view is not None and view.is_spinning()  # the turntable starts on, exactly as it always was

    win.turntable_btn.setChecked(False)  # pausing the turntable reaches the viewport...
    assert not view.is_spinning() and not view._timer.isActive()
    win.shading_buttons["wireframe"].click()  # ...and so does a shading switch.
    assert view.shading() == "wireframe"

    # A fresh load re-applies the user's choices instead of resetting them.
    win.turntable_btn.setChecked(True)
    win._model_loaded(object())
    assert view.is_spinning() and view.shading() == "wireframe"

    # Closing the window stops the turntable cleanly.
    win.close()
    assert not view.is_spinning() and not view._timer.isActive()
