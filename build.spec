from PyInstaller.utils.hooks import collect_data_files

block_cipher = None

a = Analysis(
    ["launcher.py"],
    pathex=["src"],
    binaries=[],
    datas=[
        ("data/manifest.json", "data"),
        ("data/base.lock.txt", "data"),
        ("assets", "assets"),
        # headless Blender backend for the Phase 4 head/body merge (runtime data inside a package)
        ("src/pipeline_installer/runtime/scripts", "pipeline_installer/runtime/scripts"),
    ],
    hiddenimports=[],
    excludes=[
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQml", "PySide6.QtQuick",
        "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization",
        "PySide6.QtPdf", "PySide6.QtSql", "PySide6.QtNetwork", "tkinter", "unittest", "pytest",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="EidolonSetup",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
