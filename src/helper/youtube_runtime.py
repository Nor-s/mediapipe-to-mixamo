import importlib.util
import sys
from pathlib import Path


def get_bundled_node_path():
    if getattr(sys, "frozen", False):
        candidates = [Path(sys._MEIPASS) / "node_runtime" / "node.exe"]
    else:
        module = importlib.util.find_spec("nodejs_wheel")
        candidates = []
        if module and module.origin:
            candidates.append(Path(module.origin).parent / "node.exe")
        candidates.append(Path(sys.prefix) / "Scripts" / "node.exe")
    return next((str(path) for path in candidates if path.is_file()), None)
