"""Make MediaPipe's bundled OpenCV DLL discoverable in frozen Windows builds."""

import os
import sys
import traceback


if sys.platform == "win32" and getattr(sys, "frozen", False):
    diagnostic_path = os.path.join(os.path.dirname(sys.executable), "capture-startup-diagnostic.txt")
    diagnostics_enabled = (os.environ.get("MP2MM_DIAGNOSTICS") == "1" or os.environ.get("MP2MM_DIAGNOSTICS") == "1")

    def record_stage(message):
        if diagnostics_enabled:
            with open(diagnostic_path, "a", encoding="utf-8") as diagnostic:
                diagnostic.write(message + "\n")

    record_stage("runtime hook entered")
    mediapipe_dll_dir = os.path.join(sys._MEIPASS, "mediapipe", "python")
    if os.path.isdir(mediapipe_dll_dir):
        # Some Windows builds do not include nested package directories in the
        # loader search path, even when the extension itself is importable.
        os.environ["PATH"] = mediapipe_dll_dir + os.pathsep + os.environ.get("PATH", "")
        # Keep the handle alive for the lifetime of the process.
        _mediapipe_dll_directory = os.add_dll_directory(mediapipe_dll_dir)
        record_stage("MediaPipe DLL directory registered")

        # Native libraries are loaded when conversion starts. Register the
        # directory here without initializing MediaPipe before the window opens.
