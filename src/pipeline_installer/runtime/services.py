"""Start and stop ComfyUI and llama-server as hidden background processes."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from ..commands import comfy_command, gpu_env, llm_command, llm_env
from ..config import InstallConfig
from .llm import LlmClient
from .orchestrator import comfy_alive

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ServiceManager:
    def __init__(self, cfg: InstallConfig):
        self.cfg = cfg
        self._procs: dict[str, subprocess.Popen] = {}

    def _spawn(self, name: str, cmd: list[str], env_extra: dict[str, str], cwd: Optional[Path]) -> None:
        self.cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.cfg.logs_dir / f"{name}.log", "ab")
        env = {**os.environ, **env_extra, "PYTHONUNBUFFERED": "1"}
        self._procs[name] = subprocess.Popen(
            cmd, cwd=str(cwd) if cwd else None, env=env, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW,
        )

    def comfy_running(self) -> bool:
        return comfy_alive(self.cfg.comfy_url)

    def llm_running(self) -> bool:
        return bool(self.cfg.llm) and LlmClient(self.cfg.llm_url).is_ready()

    def start_comfy(self, timeout: int = 240) -> None:
        if self.comfy_running():
            return
        self._spawn("comfyui", comfy_command(self.cfg), gpu_env(self.cfg), self.cfg.comfy_dir)
        self._wait(lambda: self.comfy_running(), "ComfyUI", "comfyui", timeout)

    def start_llm(self, timeout: int = 180) -> None:
        if not self.cfg.llm or self.llm_running():
            return
        self._spawn("llm", llm_command(self.cfg), llm_env(self.cfg), None)
        self._wait(lambda: self.llm_running(), "the language model", "llm", timeout)

    def _wait(self, ready, label: str, proc_name: str, timeout: int) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if ready():
                return
            proc = self._procs.get(proc_name)
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"{label} stopped unexpectedly. See logs\\{proc_name}.log in the install folder.")
            time.sleep(1.0)
        raise RuntimeError(f"{label} did not start within {timeout} seconds. See logs\\{proc_name}.log.")

    def stop_all(self) -> None:
        for proc in self._procs.values():
            if proc.poll() is None:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, creationflags=_NO_WINDOW)
        self._procs.clear()
