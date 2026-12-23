"""Shared Qt theme: dark, minimal, one cyan accent."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from string import Template

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPalette, QPen

BG = "#0F1115"
PANEL = "#161A21"
ELEV = "#1D222B"
ELEV_HOVER = "#232937"
SINK = "#12151C"  # recessed tier: input and progress-groove fill, a well sunk into the card surface
BORDER = "#2A313D"
BORDER_HOVER = "#3A4352"
TEXT = "#ECEEF2"
MUTED = "#8A94A6"
FAINT = "#5B6475"
DISABLED = "#7A8494"  # disabled text: readable while a run locks the form, still clearly not interactive
DISABLED_BORDER = "#3A4250"
ACCENT = "#6EE7F9"
ACCENT_HOVER = "#4CD5EA"
ACCENT_TINT = "rgba(110, 231, 249, 31)"
OK = "#4ADE80"
WARN = "#FBBF24"
WARN_SOFT = "#C9A24B"  # the same amber, dimmed: for notes that inform without shouting
ERR = "#F87171"

FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI"]


def _make_icons() -> dict[str, str]:
    """Small PNGs for the combo arrow and checkbox tick (QSS cannot draw these itself)."""
    try:
        folder = Path(tempfile.gettempdir()) / "eidolon_ui"
        folder.mkdir(exist_ok=True)
        icons = {}
        for name, size, color, points in (
            ("chevron", 12, MUTED, [(2.5, 4.5), (6, 8), (9.5, 4.5)]),
            ("check", 14, BG, [(3, 7.5), (6, 10.5), (11, 4)]),
        ):
            img = QImage(size, size, QImage.Format_ARGB32)
            img.fill(0)
            p = QPainter(img)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(color), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline([QPointF(x, y) for x, y in points])
            p.end()
            path = folder / f"{name}.png"
            img.save(str(path))
            icons[name] = f"url({path.as_posix()})"
        return icons
    except Exception:
        return {"chevron": "none", "check": "none"}


_QSS_TEMPLATE = Template("""
QMainWindow, QDialog, QMessageBox, #page { background: $bg; }
QWidget { color: $text; }
QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QToolTip { background: $elev; color: $text; border: 1px solid $border; padding: 6px 8px; }

QLabel { background: transparent; }
QLabel#title { font-size: 22pt; font-weight: 600; color: $text; }
QLabel#subtitle { color: $muted; font-size: 10.5pt; }
QLabel#heading { font-size: 11pt; font-weight: 600; color: $text; }
QLabel#caption { color: $muted; font-size: 8.5pt; }
QLabel#eyebrow { color: $accent; font-size: 8.5pt; font-weight: 600; }
QLabel#brand { font-size: 13pt; font-weight: 600; color: $text; }
QLabel#muted { color: $muted; }
QLabel#warn { color: $warn; }
QLabel#bad { color: $err; }
QLabel#good { color: $ok; }
QLabel:disabled, QLabel#heading:disabled, QLabel#muted:disabled { color: $disabled; }
QLabel#badge { background: $accent_tint; color: $accent; border-radius: 14px; font-weight: 600; }

QFrame#header { background: $panel; border: none; border-bottom: 1px solid $border; }
QFrame#footer { background: $panel; border: none; border-top: 1px solid $border; }
QFrame#dock { background: $panel; border: none; border-top: 1px solid $border; }
QFrame#sidebar { background: $panel; border: none; border-right: 1px solid $border; }
QFrame#panel { background: $panel; border: none; border-right: 1px solid $border; }
QFrame#stage { background: $panel; border: 1px solid $border; border-radius: 12px; }
QFrame#hud { background: $panel; border: 1px solid $border; border-radius: 10px; }  /* docked progress bar */
QFrame#strip { background: transparent; border: none; }  /* the collapsible runs filmstrip */
QFrame#thumb { background: $sink; border: 1px solid $border; border-radius: 8px; }
QFrame#thumb[clickable="true"]:hover { border: 1px solid $border_hover; }
QFrame#thumb[selected="true"] { border: 1px solid $accent; background: $accent_tint; }
QLabel#tag { background: $elev; color: $muted; border: 1px solid $border; border-radius: 4px; font-size: 7.5pt; font-weight: 600; }
QFrame#card { background: $elev; border: 1px solid $border; border-radius: 10px; }
QFrame#card[clickable="true"]:hover { border: 1px solid $border_hover; }
QFrame#card[selected="true"] { border: 1px solid $accent; background: $accent_tint; }
QFrame#card[disabled_card="true"] { background: $panel; border: 1px solid $border; }
QFrame#card[selected="true"][clickable="true"]:hover { border: 1px solid $accent; }
QFrame#card[disabled_card="true"][clickable="true"]:hover { border: 1px solid $border; }
QSplitter::handle { background: transparent; }

QPushButton { padding: 8px 18px; border-radius: 8px; border: 1px solid $border; background: $elev; color: $text; }
QPushButton:hover { background: $elev_hover; border: 1px solid $border_hover; }
QPushButton:pressed { background: $border; }
QPushButton:disabled { color: $disabled; background: $panel; border: 1px solid $disabled_border; }
QPushButton::menu-indicator { image: none; width: 0; }
QPushButton#primary { background: $accent; color: $bg; border: 1px solid $accent; font-weight: 600; padding: 10px 22px; }
QPushButton#primary:hover { background: $accent_hover; border: 1px solid $accent_hover; }
QPushButton#primary:disabled { background: #1B2D33; color: #5F94A0; border: 1px solid #1B2D33; }
QPushButton#secondary { background: transparent; border: 1px solid $accent; color: $accent; }
QPushButton#secondary:hover { background: $accent_tint; border: 1px solid $accent_hover; color: $accent_hover; }
QPushButton#secondary:disabled { background: transparent; border: 1px solid $disabled_border; color: $disabled; }
QPushButton#ghost { background: transparent; border: 1px solid transparent; color: $muted; padding: 6px 12px; }
QPushButton#ghost:hover { background: $elev; color: $text; border: 1px solid $border_hover; }
QPushButton#disclosure { background: transparent; border: none; color: $muted; padding: 4px 0; text-align: left; }
QPushButton#disclosure:hover { color: $text; background: transparent; }
QPushButton#seg { padding: 8px 16px; background: $elev; border: 1px solid $border; }
QPushButton#seg:hover { border: 1px solid $border_hover; }
QPushButton#seg:checked { background: $accent_tint; border: 1px solid $accent; color: $accent; }
QPushButton#seg:disabled { color: $disabled; background: $panel; }

QLineEdit, QPlainTextEdit, QTextBrowser, QComboBox, QDoubleSpinBox {
    background: $sink; border: 1px solid $border; border-radius: 8px; padding: 8px 10px;
    selection-background-color: #2D6B75; selection-color: $text;
}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border: 1px solid $accent; }
QPlainTextEdit[flash="true"] { border: 1px solid $accent; background: $accent_tint; }  /* the assistant just rewrote this box */
QDoubleSpinBox:disabled { color: $disabled; }
QSlider::groove:horizontal { height: 4px; background: $border; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::handle:horizontal { background: $text; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:hover { background: $accent; }
QSlider::sub-page:horizontal:disabled { background: $disabled; }
QSlider::handle:horizontal:disabled { background: $disabled; }
QLineEdit:disabled { color: $disabled; }
QTextBrowser#flat { background: transparent; border: none; padding: 0; }
QComboBox::drop-down { border: none; width: 28px; }
QComboBox::down-arrow { image: $chevron; width: 12px; height: 12px; }
QComboBox QAbstractItemView { background: $elev; border: 1px solid $border; selection-background-color: $accent_tint; outline: none; padding: 4px; }

QCheckBox { spacing: 10px; }
QCheckBox::indicator { width: 18px; height: 18px; border-radius: 5px; border: 1px solid $border_hover; background: $bg; }
QCheckBox::indicator:hover { border: 1px solid $accent; }
QCheckBox::indicator:checked { background: $accent; border: 1px solid $accent; image: $check; }
QRadioButton { spacing: 10px; }
QRadioButton:disabled { color: $disabled; }
QRadioButton#cardtitle { font-weight: 600; font-size: 11pt; }
QRadioButton::indicator { width: 16px; height: 16px; border-radius: 9px; border: 1px solid $border_hover; background: $bg; }
QRadioButton::indicator:hover { border: 1px solid $accent; }
QRadioButton::indicator:checked { border: 1px solid $accent;
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 $accent, stop:0.45 $accent, stop:0.55 $bg, stop:1 $bg); }
QRadioButton::indicator:disabled { border: 1px solid $border; background: $panel; }

QProgressBar { background: $sink; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; text-align: center; color: transparent; }
QProgressBar::chunk { background: $accent; border-radius: 3px; }

QScrollBar:vertical { background: transparent; width: 12px; margin: 2px; }
QScrollBar::handle:vertical { background: $border_hover; border-radius: 4px; min-height: 32px; }
QScrollBar::handle:vertical:hover { background: $faint; }
QScrollBar:horizontal { background: transparent; height: 12px; margin: 2px; }
QScrollBar::handle:horizontal { background: $border_hover; border-radius: 4px; min-width: 32px; }
QScrollBar::handle:horizontal:hover { background: $faint; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QMenu { background: $elev; border: 1px solid $border; border-radius: 8px; padding: 6px; }
QMenu::item { padding: 7px 26px 7px 14px; border-radius: 5px; }
QMenu::item:selected { background: $accent_tint; color: $accent; }
QMenu::separator { height: 1px; background: $border; margin: 6px 4px; }

QStatusBar { background: $bg; color: $muted; border-top: 1px solid $border; }
QStatusBar::item { border: none; }
""")


def build_qss() -> str:
    icons = _make_icons()
    return _QSS_TEMPLATE.substitute(
        bg=BG, panel=PANEL, elev=ELEV, elev_hover=ELEV_HOVER, sink=SINK, border=BORDER, border_hover=BORDER_HOVER,
        text=TEXT, muted=MUTED, faint=FAINT, disabled=DISABLED, disabled_border=DISABLED_BORDER, accent=ACCENT,
        accent_hover=ACCENT_HOVER, accent_tint=ACCENT_TINT, ok=OK, warn=WARN, err=ERR, **icons,
    )


QSS = build_qss()


def _palette() -> QPalette:
    pal = QPalette()
    for role, color in (
        (QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, ELEV), (QPalette.AlternateBase, PANEL),
        (QPalette.Text, TEXT), (QPalette.Button, ELEV), (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT),
        (QPalette.HighlightedText, BG), (QPalette.PlaceholderText, FAINT), (QPalette.ToolTipBase, ELEV),
        (QPalette.ToolTipText, TEXT), (QPalette.Link, ACCENT), (QPalette.LinkVisited, ACCENT_HOVER),
    ):
        pal.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(DISABLED))
    return pal


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSize(10)
    app.setFont(font)
    app.setPalette(_palette())
    app.setStyleSheet(QSS)


def apply_window_chrome(window) -> None:
    """Dark title bar on Windows 10/11; silently skipped where unsupported."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(window.winId()))
        dwm = ctypes.windll.dwmapi
        # dark mode, caption colour (BG), caption text colour (TEXT); COLORREF is 0x00BBGGRR
        for attr, value in ((20, 1), (35, 0x0015110F), (36, 0x00F2EEEC)):
            dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(ctypes.c_int(value)), ctypes.sizeof(ctypes.c_int))
    except Exception:
        pass


def repolish(widget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def clear_layout(layout) -> None:
    """Remove every widget now; deleteLater alone leaves them painted until the event loop runs."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
