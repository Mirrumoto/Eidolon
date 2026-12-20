"""Launcher scripts, shortcuts and the Windows uninstall entry."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import winreg
from pathlib import Path

from .commands import comfy_command, gpu_env, llm_command, llm_env
from .config import CONFIG_NAME, LEGACY_MARKERS, MARKER, InstallConfig
from .paths import app_command

APP_NAME = "Eidolon"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Eidolon"
LEGACY_APP_NAME = "3D Character Pipeline"
LEGACY_UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\3DCharacterPipeline"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _quote(parts: list[str]) -> str:
    return " ".join(f'"{p}"' if (" " in p or "\\" in p) else p for p in parts)


def _bat(lines: list[str]) -> str:
    return "\r\n".join(["@echo off", *lines, ""])


def write_launchers(cfg: InstallConfig) -> list[Path]:
    """Plain .bat launchers for users who want to run the services by hand."""
    out: list[Path] = []
    comfy = [f'set "{k}={v}"' for k, v in gpu_env(cfg).items()]
    comfy += [f'cd /d "{cfg.comfy_dir}"', _quote(comfy_command(cfg)), "pause"]
    p = cfg.root / "Start ComfyUI.bat"
    p.write_text(_bat(comfy), encoding="utf-8")
    out.append(p)

    if cfg.llm:
        llm = [f'set "{k}={v}"' for k, v in llm_env(cfg).items()]
        llm += [_quote(llm_command(cfg)), "pause"]
        p = cfg.root / "Start Language Model.bat"
        p.write_text(_bat(llm), encoding="utf-8")
        out.append(p)
    return out


def app_launcher(cfg: InstallConfig) -> Path:
    """Executable (or script) that opens the desktop app."""
    if getattr(sys, "frozen", False):
        target = cfg.root / f"{APP_NAME}.exe"
        shutil.copy2(sys.executable, target)
        return target
    src = Path(__file__).resolve().parents[1]
    target = cfg.root / f"{APP_NAME}.cmd"
    target.write_text(
        _bat([f'set "PYTHONPATH={src}"', _quote([*app_command(), "--app", "--install-dir", str(cfg.root)])]),
        encoding="utf-8",
    )
    return target


def create_shortcut(lnk: Path, target: Path, args: str = "", workdir: Path | None = None, description: str = "") -> None:
    lnk.parent.mkdir(parents=True, exist_ok=True)
    esc = lambda s: str(s).replace("'", "''")
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');"
        "$s.TargetPath = '{target}'; $s.Arguments = '{args}'; $s.WorkingDirectory = '{wd}';"
        "$s.Description = '{desc}'; $s.IconLocation = '{target},0'; $s.Save()"
    ).format(lnk=esc(lnk), target=esc(target), args=esc(args), wd=esc(workdir or target.parent), desc=esc(description))
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True, capture_output=True, creationflags=_NO_WINDOW)


def _desktop() -> Path:
    return Path(os.path.expandvars(r"%USERPROFILE%\Desktop"))


def _start_menu(name: str = APP_NAME) -> Path:
    return Path(os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs")) / name


def create_shortcuts(cfg: InstallConfig, app: Path) -> list[Path]:
    made: list[Path] = []
    menu = _start_menu()
    entries = [
        (_desktop() / f"{APP_NAME}.lnk", app, "", f"Open {APP_NAME}"),
        (menu / f"{APP_NAME}.lnk", app, "", f"Open {APP_NAME}"),
        (menu / "Uninstall.lnk", app, "--uninstall", f"Remove {APP_NAME}"),
    ]
    comfy_bat = cfg.root / "Start ComfyUI.bat"
    if comfy_bat.exists():
        entries.append((menu / "ComfyUI (advanced).lnk", comfy_bat, "", "Run ComfyUI directly"))
    for lnk, target, args, desc in entries:
        create_shortcut(lnk, target, args, cfg.root, desc)
        made.append(lnk)
    return made


def remove_shortcuts() -> None:
    for name in (APP_NAME, LEGACY_APP_NAME):
        (_desktop() / f"{name}.lnk").unlink(missing_ok=True)
        shutil.rmtree(_start_menu(name), ignore_errors=True)


def remove_legacy_artifacts(root: Path) -> None:
    """Clean up what an install made before the rename left behind."""
    for suffix in (".exe", ".cmd"):
        (root / f"{LEGACY_APP_NAME}{suffix}").unlink(missing_ok=True)
    (_desktop() / f"{LEGACY_APP_NAME}.lnk").unlink(missing_ok=True)
    shutil.rmtree(_start_menu(LEGACY_APP_NAME), ignore_errors=True)
    _delete_key(LEGACY_UNINSTALL_KEY)


def register_uninstall(cfg: InstallConfig, app: Path) -> None:
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
        winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
        winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, cfg.app_version)
        winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(cfg.root))
        winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, f'"{app}" --uninstall')
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)


def unregister_uninstall() -> None:
    _delete_key(UNINSTALL_KEY)
    _delete_key(LEGACY_UNINSTALL_KEY)


def _delete_key(path: str) -> None:
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Uninstall
# ---------------------------------------------------------------------------
class UnsafeUninstall(RuntimeError):
    pass


def check_safe_to_delete(root: Path) -> None:
    """Refuse to delete anything that is not clearly an install folder created by this app."""
    root = root.resolve()
    config = root / CONFIG_NAME
    if not config.is_file() or not any(m in config.read_text(encoding="utf-8", errors="ignore") for m in (MARKER, *LEGACY_MARKERS)):
        raise UnsafeUninstall(f"{root} does not look like a {APP_NAME} install folder.")
    if root == Path(root.anchor) or root == Path.home() or len(root.parts) < 2:
        raise UnsafeUninstall(f"Refusing to delete {root}.")


def uninstall(root: Path, keep_models: bool = False) -> None:
    check_safe_to_delete(root)
    root = root.resolve()
    remove_shortcuts()
    unregister_uninstall()

    models = root / "ComfyUI" / "models"
    llm_models = root / "llm" / "models"
    kept = [m for m in (models, llm_models) if keep_models and m.exists()]
    for child in root.iterdir():
        if child.is_dir():
            if kept and any(k.is_relative_to(child) for k in kept):
                _delete_except(child, kept)
            else:
                shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
    if not kept:
        try:
            root.rmdir()
        except OSError:
            pass


def _delete_except(folder: Path, keep: list[Path]) -> None:
    for child in folder.iterdir():
        if any(k == child or k.is_relative_to(child) for k in keep):
            if child.is_dir() and not any(k == child for k in keep):
                _delete_except(child, keep)
            continue
        shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
