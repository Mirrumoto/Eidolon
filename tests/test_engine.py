import hashlib
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

import pytest

from pipeline_installer.compat import default_gpu, llm_availability
from pipeline_installer.downloader import DownloadError, download
from pipeline_installer.engine import InstallEngine, InstallError
from pipeline_installer.hardware import SIMULATION_PROFILES, simulated_report
from pipeline_installer.manifest import Manifest
from pipeline_installer.plan import Selection


@pytest.fixture(scope="module")
def manifest():
    return Manifest.load()


@pytest.fixture()
def server(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    handler = partial(SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
    httpd = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield served, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_download_verifies_and_skips_existing(server, tmp_path):
    served, url = server
    data = b"x" * 3_000_000
    (served / "f.bin").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    dest = tmp_path / "out" / "f.bin"
    seen = []
    download(f"{url}/f.bin", dest, len(data), sha, progress=lambda d, t: seen.append(d))
    assert dest.read_bytes() == data and seen[-1] == len(data)
    (served / "f.bin").unlink()  # a second call must not need the network
    download(f"{url}/f.bin", dest, len(data), sha)


def test_download_restarts_corrupt_partial(server, tmp_path):
    served, url = server
    data = b"y" * 100_000
    (served / "g.bin").write_bytes(data)
    dest = tmp_path / "g.bin"
    dest.with_name("g.bin.part").write_bytes(b"garbage-from-an-older-attempt")
    download(f"{url}/g.bin", dest, len(data), hashlib.sha256(data).hexdigest(), retries=2)
    assert dest.read_bytes() == data


def test_download_rejects_bad_checksum(server, tmp_path):
    served, url = server
    (served / "h.bin").write_bytes(b"z" * 1000)
    with pytest.raises(DownloadError):
        download(f"{url}/h.bin", tmp_path / "h.bin", 1000, "0" * 64, retries=1)
    assert not (tmp_path / "h.bin").exists()


def test_download_404_fails_cleanly(server, tmp_path):
    _, url = server
    with pytest.raises(DownloadError):
        download(f"{url}/missing.bin", tmp_path / "m.bin", retries=1)


USABLE = [p for p in SIMULATION_PROFILES if p not in ("unsupported", "small", "none")]


@pytest.mark.parametrize("profile", USABLE)
@pytest.mark.parametrize("model_id", ["chroma", "zimage", "sdxl"])
def test_dry_run_every_profile_and_model(manifest, tmp_path, profile, model_id):
    report = simulated_report(profile)
    gpu = default_gpu(report, manifest)
    content = "uncensored" if model_id != "chroma" else "standard"
    llm = llm_availability(report, gpu, model_id, manifest)
    size = next((s for s, a in llm.items() if a.enabled), None)
    sel = Selection(model_id, content, "uncanny", gpu.id, size, llm[size].placement if size else Selection(model_id).llm_placement,
                    str(tmp_path / "install"), "", ["hunyuan"])
    progress, logs = [], []
    engine = InstallEngine(sel, manifest, report, dry_run=True, on_progress=lambda f, s, d: progress.append(f), on_log=logs.append)
    result = engine.run()
    assert progress[-1] == 1.0 and progress == sorted(progress)
    assert result.config.image_model == model_id and result.config.gpu.vendor == gpu.vendor
    assert (result.config.llm is not None) == (size is not None)
    assert not (tmp_path / "install").exists()  # dry run touches nothing
    assert any("[dry run] Download" in line for line in logs)


def test_engine_rejects_insufficient_disk(manifest, tmp_path, monkeypatch):
    report = simulated_report("nvidia-24")
    sel = Selection("chroma", "standard", "uncanny", "nvidia:0", None, install_dir=str(tmp_path / "i"))
    monkeypatch.setattr("pipeline_installer.engine.disk_free_gb", lambda p: 5.0)
    with pytest.raises(InstallError, match="disk space"):
        InstallEngine(sel, manifest, report, dry_run=True).run()


def test_engine_rejects_non_empty_folder(manifest, tmp_path):
    (tmp_path / "other.txt").write_text("x")
    report = simulated_report("nvidia-24")
    sel = Selection("chroma", "standard", "uncanny", "nvidia:0", None, install_dir=str(tmp_path))
    with pytest.raises(InstallError, match="already contains"):
        InstallEngine(sel, manifest, report, dry_run=True).run()


def test_engine_cancel(manifest, tmp_path):
    from pipeline_installer.downloader import Cancelled

    report = simulated_report("nvidia-24")
    sel = Selection("sdxl", "standard", "uncanny", "nvidia:0", None, install_dir=str(tmp_path / "i"))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        InstallEngine(sel, manifest, report, dry_run=True, cancel=cancel).run()
