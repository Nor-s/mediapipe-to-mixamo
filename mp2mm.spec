# -*- mode: python ; coding: utf-8 -*-

import os
import sys
import importlib.util
from PyInstaller.utils.hooks import collect_data_files

block_cipher = None
conda_expat = os.path.join(sys.prefix, 'Library', 'bin', 'libexpat.dll')
python_expat = os.path.join(sys.base_prefix, 'DLLs', 'libexpat.dll')
expat_runtime = conda_expat if os.path.isfile(conda_expat) else python_expat
extra_binaries = [(expat_runtime, '.')] if os.path.isfile(expat_runtime) else []
node_module = importlib.util.find_spec('nodejs_wheel')
if node_module and node_module.origin:
    node_runtime = os.path.join(os.path.dirname(node_module.origin), 'node.exe')
    if os.path.isfile(node_runtime):
        extra_binaries.append((node_runtime, 'node_runtime'))
def get_mediapipe_path():
    import mediapipe
    mediapipe_path = mediapipe.__path__[0]
    return mediapipe_path


a = Analysis(
    ['src/main.py'],
    pathex=[],
    binaries=extra_binaries,
    datas=collect_data_files('yt_dlp_ejs'),
    hiddenimports=[
        'yt_dlp_ejs',
        'yt_dlp_ejs.yt.solver',
        'yt_dlp.extractor.youtube.jsc',
        'yt_dlp.extractor.youtube.jsc._builtin.node',
    ],
    hookspath=['mp2mm_hooks'],
    hooksconfig={},
    runtime_hooks=['mp2mm_hooks/runtime_mediapipe_dlls.py'],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
mediapipe_tree = Tree(get_mediapipe_path(), prefix='mediapipe', excludes=["*.pyc"])
a.datas += mediapipe_tree
pose_model_tree = Tree(
    os.path.join(os.getcwd(), 'src', 'models'),
    prefix='models',
    excludes=["*.pyc"],
)
a.datas += pose_model_tree
a.binaries = filter(lambda x: 'mediapipe' not in x[0], a.binaries)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='mp2mm',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='mp2mm',
)
app = BUNDLE(
    coll,
    name='mp2mm.app',
    icon=None,
    bundle_identifier=None,
)

