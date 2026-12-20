"""Command line entry point.

    python -m pipeline_installer                      installer wizard
    python -m pipeline_installer --simulate amd-24    wizard with fake hardware, nothing installed
    python -m pipeline_installer --detect             print detected hardware as JSON
    python -m pipeline_installer --app [--install-dir D]   the desktop app
    python -m pipeline_installer --uninstall [--install-dir D]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from .config import CONFIG_NAME, InstallConfig, find_install_dir_from_exe
from .hardware import SIMULATION_PROFILES, detect_hardware, simulated_report
from .manifest import Manifest


def _resolve_install_dir(arg: Optional[str]) -> Optional[Path]:
    if arg:
        return Path(arg)
    return find_install_dir_from_exe(Path(sys.executable).parent) if getattr(sys, "frozen", False) else None


def _run_uninstall(install_dir: Path, from_temp: bool) -> int:
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import system_integration as si
    from .gui.styles import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    try:
        si.check_safe_to_delete(install_dir)
    except si.UnsafeUninstall as exc:
        QMessageBox.critical(None, si.APP_NAME, str(exc))
        return 1

    if not from_temp:
        box = QMessageBox(QMessageBox.Question, si.APP_NAME, f"Remove {si.APP_NAME} from\n{install_dir}?")
        everything = box.addButton("Remove everything", QMessageBox.AcceptRole)
        keep = box.addButton("Remove but keep downloaded models", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (everything, keep):
            return 0
        keep_models = clicked is keep
        # A running exe cannot delete itself, so continue from a temporary copy.
        if getattr(sys, "frozen", False) and Path(sys.executable).resolve().is_relative_to(install_dir.resolve()):
            tmp = Path(tempfile.mkdtemp()) / "uninstall.exe"
            shutil.copy2(sys.executable, tmp)
            args = [str(tmp), "--uninstall", "--install-dir", str(install_dir), "--from-temp"] + (["--keep-models"] if keep_models else [])
            subprocess.Popen(args, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
            return 0
        si.uninstall(install_dir, keep_models)
        QMessageBox.information(None, si.APP_NAME, "Removed.")
        return 0

    si.uninstall(install_dir, keep_models="--keep-models" in sys.argv)
    QMessageBox.information(None, si.APP_NAME, "Removed.")
    if getattr(sys, "frozen", False):
        subprocess.Popen(f'cmd /c ping -n 4 127.0.0.1 >nul & rmdir /s /q "{Path(sys.executable).parent}"', shell=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="pipeline_installer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", metavar="PROFILE", choices=SIMULATION_PROFILES, help="pretend to have this hardware; nothing is installed")
    ap.add_argument("--detect", action="store_true", help="print detected hardware as JSON and exit")
    ap.add_argument("--out", help="with --detect: write the JSON to this file instead of printing")
    ap.add_argument("--app", action="store_true", help="open the desktop app")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--install-dir")
    ap.add_argument("--from-temp", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--keep-models", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    manifest = Manifest.load()

    if args.detect:
        report = simulated_report(args.simulate) if args.simulate else detect_hardware(manifest.data["amd_name_to_gfx"])
        text = json.dumps(report.to_dict(), indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if args.uninstall:
        install_dir = _resolve_install_dir(args.install_dir)
        if install_dir is None:
            print("Use --install-dir to say which installation to remove.", file=sys.stderr)
            return 2
        return _run_uninstall(install_dir, args.from_temp)

    if args.app:
        install_dir = _resolve_install_dir(args.install_dir)
        if install_dir is None or not (install_dir / CONFIG_NAME).is_file():
            print("No installation found. Run setup first, or pass --install-dir.", file=sys.stderr)
            return 2
        from .gui.app_window import run_app

        return run_app(InstallConfig.load(install_dir))

    # A packaged exe that was copied into an install folder opens the app instead of setup.
    if getattr(sys, "frozen", False):
        installed = find_install_dir_from_exe(Path(sys.executable).parent)
        if installed is not None:
            from .gui.app_window import run_app

            return run_app(InstallConfig.load(installed))

    from .gui.wizard import run_wizard

    return run_wizard(manifest, args.simulate)


if __name__ == "__main__":
    sys.exit(main())
