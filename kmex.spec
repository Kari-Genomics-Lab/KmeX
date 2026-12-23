# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for KmeX — works on macOS, Windows and Linux.
# Build on each OS with:   pyinstaller --noconfirm kmex.spec
# PyInstaller cannot cross-compile: each platform's app must be built on that platform
# (see .github/workflows/build.yml, which does this automatically).
#
# NOTE: The Data/ folder (genomes, bedfiles) is intentionally NOT bundled — users load
# their own FASTA files through the GUI.
import sys
from PyInstaller.utils.hooks import collect_data_files

ctk_datas = collect_data_files('customtkinter')

if sys.platform == 'win32':
    exe_icon = 'assets/icons/kmex.ico'
elif sys.platform == 'darwin':
    exe_icon = 'assets/icons/kmex.icns'
else:
    exe_icon = None  # Linux executables have no embedded icon; the window icon is set at runtime

a = Analysis(
    ['kmex.py'],
    pathex=['.'],
    binaries=[],
    datas=[
        ('assets', 'assets'),  # logos, button images and icons only (~5 MB)
        *ctk_datas,
    ],
    hiddenimports=[
        'PIL._tkinter_finder',
        'sklearn.utils._cython_blas',
        'sklearn.neighbors._partition_nodes',
        'sklearn.tree._utils',
        'scipy.special.cython_special',
        'matplotlib.backends.backend_tkagg',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Heavy packages that are not used by the GUI
    excludes=['IPython', 'jupyter', 'notebook', 'pytest', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='KmeX',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # no terminal window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=exe_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='KmeX',
)

if sys.platform == 'darwin':
    app = BUNDLE(
        coll,
        name='KmeX.app',
        icon='assets/icons/kmex.icns',
        bundle_identifier='com.kmex.app',
        info_plist={
            'CFBundleName': 'KmeX',
            'CFBundleDisplayName': 'KmeX',
            'NSHighResolutionCapable': True,
            'LSMinimumSystemVersion': '11.0',
        },
    )
