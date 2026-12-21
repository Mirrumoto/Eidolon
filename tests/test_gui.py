import json
import os
import threading
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pipeline_installer.config import GpuChoice, InstallConfig, LlmConfig  # noqa: E402
from pipeline_installer.gui import app_window  # noqa: E402
from pipeline_installer.gui.styles import QSS  # noqa: E402
from pipeline_installer.gui.wizard import (  # noqa: E402
    FinishPage, InstallPage, LicensePage, ReviewPage, ScanPage, SettingsPage, WizardState, WizardWindow,
)
from pipeline_installer.manifest import Manifest  # noqa: E402
from pipeline_installer.paths import assets_path  # noqa: E402
from pipeline_installer.runtime.prompts import CharacterSpec  # noqa: E402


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
    assert win.pos_edit.toPlainText().startswith("character turnaround sheet")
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
    assert win.send_btn.isEnabled()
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
    assert win.chat_queue == ["a tired soldier"] and not calls and win.spec is None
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


# -- resolution choice ------------------------------------------------------------------------------
def test_large_is_greyed_out_when_the_card_cannot_take_it(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=15.9))
    assert win.res_buttons["standard"].isEnabled() and win.res_buttons["standard"].isChecked()
    assert not win.res_buttons["large"].isEnabled()
    assert "15.9".split(".")[0] in win.res_buttons["large"].toolTip() or "16" in win.res_buttons["large"].toolTip()
    win.res_buttons["large"].click()  # a disabled button cannot be selected
    assert win.resolution_key == "standard" and "1152x768 frame" in win.pos_edit.toPlainText()
    win.close()


def test_large_is_default_on_a_big_card_and_switching_updates_the_prompt(app, tmp_path, no_services):
    win = app_window.MainWindow(make_cfg(tmp_path, False, vram=24.0))
    assert win.res_buttons["large"].isEnabled() and win.res_buttons["large"].isChecked()
    assert "1536x1024 frame" in win.pos_edit.toPlainText()
    win.res_buttons["standard"].setChecked(True)
    assert win.canvas == (1152, 768)
    assert "1152x768 frame" in win.pos_edit.toPlainText() and "1536x1024 frame" not in win.pos_edit.toPlainText()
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
    assert win.pos_edit.toPlainText() == example_prompts("sdxl", win.canvas)[0]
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
    assert "1152x768 frame" in win.pos_edit.toPlainText()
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
