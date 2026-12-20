"""The install engine: runs every step, reports progress, supports cancel and a no-side-effects dry run."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import __version__
from . import system_integration as si
from .commands import parse_vulkan_devices, pick_by_name
from .compat import needs_low_vram_overrides
from .config import GpuChoice, InstallConfig, LlmConfig
from .downloader import Cancelled, DownloadError, download
from .hardware import GpuInfo, HardwareReport, disk_free_gb
from .manifest import Manifest
from .paths import assets_path, data_path
from .plan import ENV_ESTIMATE_GB, DownloadItem, InstallPlan, Selection, build_plan

ProgressFn = Callable[[float, str, str], None]  # overall fraction 0..1, step label, detail
LogFn = Callable[[str], None]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PYPI = "https://pypi.org/simple"


class InstallError(RuntimeError):
    pass


@dataclass
class InstallResult:
    config: InstallConfig
    launcher: Path
    warnings: list[str] = field(default_factory=list)


class InstallEngine:
    def __init__(
        self,
        selection: Selection,
        manifest: Manifest,
        report: HardwareReport,
        dry_run: bool = False,
        on_progress: Optional[ProgressFn] = None,
        on_log: Optional[LogFn] = None,
        cancel: Optional[threading.Event] = None,
    ):
        gpu = report.by_id(selection.gpu_id)
        if gpu is None:
            raise InstallError("The selected graphics card is no longer available. Rescan and try again.")
        self.sel, self.manifest, self.report, self.gpu = selection, manifest, report, gpu
        self.dry_run = dry_run
        self.plan: InstallPlan = build_plan(selection, manifest, gpu.vendor)
        self._on_progress = on_progress or (lambda *_: None)
        self._on_log = on_log or (lambda _m: None)
        self.cancel = cancel or threading.Event()
        self.root = Path(selection.install_dir)
        self.warnings: list[str] = []

        self._env_units = int(ENV_ESTIMATE_GB[gpu.vendor] * 1024**3)
        self._total_units = self.plan.download_bytes + self._env_units
        self._done_units = 0
        self._step_label = ""

    # -- helpers ----------------------------------------------------------
    def log(self, msg: str) -> None:
        self._on_log(msg)

    def act(self, msg: str) -> bool:
        """Log an action; returns True when it should really be performed."""
        self.log(("[dry run] " if self.dry_run else "") + msg)
        return not self.dry_run

    def _advance(self, units: float, detail: str = "") -> None:
        self._done_units = min(self._total_units, self._done_units + units)
        self._on_progress(self._done_units / max(1, self._total_units), self._step_label, detail)

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    @property
    def uv(self) -> Path:
        return self.root / "tools" / "uv" / "uv.exe"

    def _uv_env(self) -> dict[str, str]:
        import os

        return {
            **os.environ,
            "UV_PYTHON_INSTALL_DIR": str(self.root / "python"),
            "UV_CACHE_DIR": str(self.root / "_cache" / "uv"),
            "UV_PYTHON_PREFERENCE": "only-managed",
            "UV_LINK_MODE": "copy",
            "PYTHONUTF8": "1",
        }

    def _run(self, cmd: list[str], env: Optional[dict[str, str]] = None, cwd: Optional[Path] = None, timeout: int = 3600) -> str:
        self.log("$ " + " ".join(cmd))
        proc = subprocess.Popen(
            cmd, env=env, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW,
        )
        lines: list[str] = []
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip()
                lines.append(line)
                if line:
                    self.log(line)
                if self.cancel.is_set():
                    proc.kill()
                    raise Cancelled()
            code = proc.wait()
        finally:
            timer.cancel()
        if code != 0:
            raise InstallError(f"A setup command failed (exit code {code}). Last output: {' | '.join(lines[-4:])}")
        return "\n".join(lines)

    def _download(self, item: DownloadItem) -> Path:
        dest = self.root / item.dest
        if not self.act(f"Download {item.label} ({item.size / 1024**3:.2f} GB)" if item.size else f"Download {item.label}"):
            self._advance(item.size, item.label)
            return dest
        last = 0

        def progress(done: int, total: int) -> None:
            nonlocal last
            self._advance(done - last, f"{item.label}  {done / 1024**3:.2f} / {(total or item.size) / 1024**3:.2f} GB")
            last = done

        try:
            download(item.url, dest, item.size, item.sha256, self.sel.hf_token, progress, self.cancel)
        except DownloadError as exc:
            raise InstallError(str(exc)) from exc
        return dest

    def _step(self, label: str) -> None:
        self._check_cancel()
        self._step_label = label
        self.log(f"=== {label}")
        self._on_progress(self._done_units / max(1, self._total_units), label, "")

    # -- steps ------------------------------------------------------------
    def run(self) -> InstallResult:
        try:
            self._prepare()
            self._get_uv()
            self._python_env()
            self._comfyui()
            self._pipeline_files()
            self._models()
            if self.sel.llm_size:
                self._llm_runtime()
            cfg = self._verify()
            launcher = self._finalize(cfg)
        except Cancelled:
            self.log("Cancelled by the user.")
            raise
        self._on_progress(1.0, "Done", "")
        return InstallResult(cfg, launcher, self.warnings)

    def _prepare(self) -> None:
        self._step("Checking your system")
        free = disk_free_gb(self.root)
        if free < self.plan.disk_required_gb:
            raise InstallError(f"Not enough disk space: {self.plan.disk_required_gb:.0f} GB needed, {free:.0f} GB free.")
        if self.root.exists() and any(self.root.iterdir()) and not (self.root / "install.json").exists():
            raise InstallError(f"{self.root} already contains other files. Choose an empty folder.")
        if self.act(f"Create {self.root}"):
            for sub in ("_downloads", "tools", "workflows", "logs"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)

    def _get_uv(self) -> None:
        self._step("Downloading Python tooling")
        item = next(i for i in self.plan.items if i.id == "uv")
        zip_path = self._download(item)
        if self.act("Unpack uv"):
            _extract(zip_path, self.root / "tools" / "uv")
            if not self.uv.exists():
                found = next((self.root / "tools" / "uv").rglob("uv.exe"), None)
                if not found:
                    raise InstallError("uv.exe was not found in the downloaded archive.")
                shutil.move(str(found), str(self.uv))

    def _python_env(self) -> None:
        self._step("Setting up Python and PyTorch (this takes a while)")
        env_dir = self.root / "env"
        py = env_dir / "Scripts" / "python.exe"
        if not self.act(f"Create Python {self.manifest.data['python']} environment"):
            self._advance(self._env_units, "dry run")
            return
        env = self._uv_env()
        self._run([str(self.uv), "venv", str(env_dir), "--python", self.manifest.data["python"], "--clear"], env)
        self._advance(self._env_units * 0.1, "Python ready")

        self._run([str(self.uv), "pip", "install", "--python", str(py), "--no-deps", "-r", str(data_path("base.lock.txt"))], env)
        self._advance(self._env_units * 0.2, "ComfyUI packages installed")

        spec = self.manifest.data["torch"][self.gpu.vendor]
        if self.gpu.vendor == "amd":
            packages = [p.replace("{gfx}", self.gpu.gfx or "") for p in [spec["extra_template"], *spec["packages"]]]
        else:
            packages = list(spec["packages"])

        def install(pkgs: list[str]) -> None:
            self._run(
                [str(self.uv), "pip", "install", "--python", str(py), "--index-url", spec["index"],
                 "--extra-index-url", PYPI, "--index-strategy", "unsafe-best-match", *pkgs],
                env,
            )

        try:
            install(packages)
        except InstallError:
            if self.gpu.vendor != "amd":
                raise
            self.log("Retrying without the torchvision device package...")
            install([re.sub(r"\[device-[^\]]+\]", "", p) if p.startswith("torchvision") else p for p in packages])
        self._advance(self._env_units * 0.7, "PyTorch installed")

    def _comfyui(self) -> None:
        self._step("Installing ComfyUI")
        item = next(i for i in self.plan.items if i.id == "comfyui")
        zip_path = self._download(item)
        commit = self.manifest.data["comfyui"]["commit"]
        target = self.root / "ComfyUI"
        if not self.act(f"Unpack ComfyUI {self.manifest.data['comfyui']['version']} ({commit[:8]})"):
            return
        if (target / ".pipeline_commit").exists() and (target / ".pipeline_commit").read_text().strip() == commit:
            return
        staging = self.root / "_downloads" / "comfy_unpack"
        shutil.rmtree(staging, ignore_errors=True)
        _extract(zip_path, staging)
        inner = next(p for p in staging.iterdir() if p.is_dir())
        if target.exists():
            shutil.rmtree(target / "custom_nodes", ignore_errors=True)  # keep models, replace code
            for child in inner.iterdir():
                dest = target / child.name
                if dest.is_dir() and child.name != "models":
                    shutil.rmtree(dest)
                if child.name != "models" or not dest.exists():
                    shutil.move(str(child), str(dest))
        else:
            shutil.move(str(inner), str(target))
        shutil.rmtree(staging, ignore_errors=True)
        (target / ".pipeline_commit").write_text(commit, encoding="utf-8")

    def _pipeline_files(self) -> None:
        self._step("Installing pipeline files")
        model = self.manifest.image_models[self.sel.image_model]
        variant_key = self.sel.variant_key(self.manifest)
        if not self.act(f"Install workflow for {model['title']} and the 3-view nodes"):
            return
        comfy = self.root / "ComfyUI"
        node_dest = comfy / "custom_nodes" / "auto_split_3view"
        shutil.copytree(assets_path("custom_nodes", "auto_split_3view"), node_dest, dirs_exist_ok=True)
        (comfy / "input").mkdir(parents=True, exist_ok=True)
        for png in assets_path("input").glob("*.png"):
            shutil.copy2(png, comfy / "input")
        (self.root / "tools").mkdir(exist_ok=True)
        shutil.copy2(assets_path("scripts", "generate_openpose_strip.py"), self.root / "tools")

        wf = json.loads(assets_path("workflows", model["workflow"]).read_text(encoding="utf-8"))
        overrides = list(model["variants"][variant_key]["overrides"])
        if needs_low_vram_overrides(self.gpu, self.manifest, self.sel.image_model):
            overrides += model.get("low_vram_overrides", [])
        for ov in overrides:
            wf[ov["node"]]["inputs"][ov["input"]] = ov["value"]
        (self.root / "workflows").mkdir(exist_ok=True)
        (self.root / "workflows" / "text_to_3d_api.json").write_text(json.dumps(wf, indent=2), encoding="utf-8")

    def _models(self) -> None:
        self._step("Downloading models")
        for item in self.plan.items:
            if item.dest.startswith("_downloads/"):
                continue
            self._check_cancel()
            self._download(item)

    def _llm_runtime(self) -> None:
        self._step("Installing the language model runtime")
        item = next(i for i in self.plan.items if i.id == "llama_cpp")
        zip_path = self._download(item)
        if not self.act("Unpack llama.cpp"):
            return
        bin_dir = self.root / "llm" / "bin"
        _extract(zip_path, bin_dir)
        server = next(bin_dir.rglob("llama-server.exe"), None)
        if server is None:
            raise InstallError("llama-server.exe was not found in the downloaded archive.")
        if server.parent != bin_dir:
            for child in server.parent.iterdir():
                shutil.move(str(child), str(bin_dir / child.name))

    def _verify(self) -> InstallConfig:
        self._step("Checking that your graphics card works")
        device_index = self.gpu.vendor_index
        llm_cfg: Optional[LlmConfig] = None

        if not self.dry_run:
            device_index = self._resolve_torch_device()
        else:
            self.log("[dry run] Skip PyTorch device check")

        if self.sel.llm_size:
            fid = self.manifest.llm_file_id(self.sel.llm_size, self.sel.content)
            llm = self.manifest.llms[self.sel.llm_size]
            vulkan: Optional[int] = None
            placement = self.sel.llm_placement.kind
            llm_gpu: Optional[GpuInfo] = self.report.by_id(self.sel.llm_placement.gpu_id) if self.sel.llm_placement.gpu_id else None
            if placement == "gpu" and llm_gpu is not None and not self.dry_run:
                vulkan = self._resolve_vulkan_device(llm_gpu)
            llm_cfg = LlmConfig(
                size=self.sel.llm_size,
                label=llm["variants"][self.sel.content]["label"],
                model_file=self.manifest.file(fid).dest,
                placement=placement,
                gpu_name=llm_gpu.name if llm_gpu else None,
                vulkan_device=vulkan,
            )

        variant_key = self.sel.variant_key(self.manifest)
        return InstallConfig(
            install_dir=str(self.root),
            app_version=__version__,
            image_model=self.sel.image_model,
            variant=variant_key,
            content=self.sel.content,
            prompt_style=self.manifest.image_models[self.sel.image_model]["prompt_style"],
            gpu=GpuChoice(self.gpu.id, self.gpu.name, self.gpu.vendor, device_index, self.gpu.gfx, self.gpu.total_gb),
            llm=llm_cfg,
            manifest_snapshot=self._snapshot(),
        )

    def _resolve_torch_device(self) -> int:
        import os

        code = (
            "import json, torch;"
            "n = torch.cuda.device_count() if torch.cuda.is_available() else 0;"
            "print(json.dumps([[i, torch.cuda.get_device_name(i)] for i in range(n)]))"
        )
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
        try:
            out = self._run([str(self.root / "env" / "Scripts" / "python.exe"), "-c", code], env, timeout=300)
            devices = [(int(i), str(n)) for i, n in json.loads(out.strip().splitlines()[-1])]
        except Exception as exc:  # install is still usable once drivers are fixed
            self.warnings.append(f"PyTorch could not start a GPU check ({exc}). Update your graphics driver and reopen the app.")
            return self.gpu.vendor_index
        if not devices:
            self.warnings.append("PyTorch cannot see your graphics card. Update your graphics driver, restart, and run the app again.")
            return self.gpu.vendor_index
        if self.gpu.vendor == "nvidia":
            return self.gpu.vendor_index
        same_name = [g for g in self.report.gpus if g.vendor == "amd" and g.name == self.gpu.name]
        ordinal = same_name.index(self.gpu) if self.gpu in same_name else 0
        picked = pick_by_name(devices, self.gpu.name, ordinal)
        if picked is None:
            self.warnings.append(f"Could not match {self.gpu.name} to a PyTorch device (found: {devices}). Check HIP_VISIBLE_DEVICES in the launcher.")
            return self.gpu.vendor_index
        return picked

    def _resolve_vulkan_device(self, gpu: GpuInfo) -> Optional[int]:
        server = self.root / "llm" / "bin" / "llama-server.exe"
        try:
            out = self._run([str(server), "--list-devices"], timeout=120)
        except Exception as exc:
            self.warnings.append(f"Could not list graphics devices for the language model ({exc}). It will use the default device.")
            return None
        same = [g for g in self.report.gpus if g.name == gpu.name]
        picked = pick_by_name(parse_vulkan_devices(out), gpu.name, same.index(gpu) if gpu in same else 0)
        if picked is None:
            self.warnings.append(f"Could not match {gpu.name} to a Vulkan device. The language model will use the default device.")
        return picked

    def _snapshot(self) -> dict:
        ids = self.manifest.model_file_ids(self.sel.image_model, self.sel.variant_key(self.manifest))
        if self.sel.llm_size:
            ids.append(self.manifest.llm_file_id(self.sel.llm_size, self.sel.content))
        return {
            "comfyui_commit": self.manifest.data["comfyui"]["commit"],
            "llama_cpp_tag": self.manifest.data["llama_cpp"]["tag"] if self.sel.llm_size else None,
            "files": {i: self.manifest.data["files"][i]["sha256"] for i in ids},
        }

    def _finalize(self, cfg: InstallConfig) -> Path:
        self._step("Creating shortcuts")
        launcher = self.root / f"{si.APP_NAME}.exe"
        if not self.act("Write configuration, launchers, shortcuts and the uninstaller entry"):
            return launcher
        cfg.save()
        si.remove_legacy_artifacts(self.root)
        si.write_launchers(cfg)
        launcher = si.app_launcher(cfg)
        try:
            si.create_shortcuts(cfg, launcher)
            si.register_uninstall(cfg, launcher)
        except Exception as exc:
            self.warnings.append(f"Shortcuts could not be created ({exc}). Start the app from {launcher}.")
        shutil.rmtree(self.root / "_downloads", ignore_errors=True)
        return launcher


def _extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if root not in target.parents and target != root:
                raise InstallError(f"Unsafe path in archive: {member.filename}")
        zf.extractall(dest)
