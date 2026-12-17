# PyInstaller build recipe, the same on Windows and on Raspberry Pi (Linux).
# Build with build_windows.bat (Windows) or build_pi.sh (Raspberry Pi); the result is
#   dist/DisplayTester/DisplayTester(.exe)   plus its _internal folder.
# PyInstaller cannot cross-compile: build the Pi version ON the Pi.

a = Analysis(
    ["tester.py"],
    pathex=["."],
    datas=[
        ("webapp/templates", "webapp/templates"),
        ("config/test_plan.json", "config"),
    ],
    hiddenimports=["inspect_board", "camera_settings", "webapp.app"],
    excludes=["tkinter", "matplotlib", "PyQt5", "PySide6", "IPython", "pytest", "docx", "PIL"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DisplayTester",
    console=True,          # keeps the window that shows the address and lets you stop the server
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DisplayTester", upx=False)
