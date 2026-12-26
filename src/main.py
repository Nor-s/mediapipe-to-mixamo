# To add a new cell, type '# %%'
# To add a new markdown cell, type '# %% [markdown]'
# %%
# from multiprocessing import freeze_support
import json
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QWidget, QGridLayout, QLabel, QSpinBox, QCheckBox, QPushButton
from PyQt5 import QtGui
from PyQt5.QtCore import Qt, QThread, QTimer, QLockFile, pyqtSignal
import sys
from pyqt_gui.text_code1 import Ui_Dialog
import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from urllib.request import Request, urlopen
from collections import OrderedDict


def is_youtube_url(value):
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https"):
            return False
        if host == "youtu.be":
            return bool(parsed.path.strip("/"))
        if host != "youtube.com" and not host.endswith(".youtube.com"):
            return False
        if parsed.path.rstrip("/") == "/watch":
            return bool(parse_qs(parsed.query).get("v"))
        parts = parsed.path.strip("/").split("/")
        return len(parts) >= 2 and parts[0] in ("shorts", "live", "embed", "v") and bool(parts[1])
    except ValueError:
        return False


class YouTubePreviewWorker(QThread):
    image_ready = pyqtSignal(str, bytes, str)
    failed = pyqtSignal(str)

    def __init__(self, url, parent=None):
        super().__init__(parent)
        self.url = url

    def run(self):
        shown = False
        try:
            import yt_dlp
            import yt_dlp.extractor.youtube.jsc  # register the bundled JS provider
            from helper.youtube_runtime import get_bundled_node_path
            node = get_bundled_node_path()
            options = {
                "quiet": True, "no_warnings": True, "noplaylist": True,
                "socket_timeout": 8, "retries": 0, "extractor_retries": 0,
                "format": "best[ext=mp4][height<=480]/bestvideo[ext=mp4][height<=480]/bestvideo[height<=480]/best",
            }
            if node:
                options["js_runtimes"] = {"node": {"path": node}}
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(self.url, download=False)
            if not info:
                raise ValueError("No video information")
            thumbnail = info.get("thumbnail")
            if thumbnail:
                try:
                    request = Request(thumbnail, headers={"User-Agent": "Mozilla/5.0"})
                    with urlopen(request, timeout=8) as response:
                        data = response.read(5 * 1024 * 1024 + 1)
                    if len(data) <= 5 * 1024 * 1024:
                        self.image_ready.emit(self.url, data, "YouTube thumbnail")
                        shown = True
                except Exception:
                    pass
            # Prefer the actual first video frame when the stream is accessible.
            stream = info.get("url")
            if stream:
                try:
                    import cv2
                    cap = cv2.VideoCapture(stream, cv2.CAP_FFMPEG, [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000,
                    ])
                    try:
                        ok, frame = cap.read() if cap.isOpened() else (False, None)
                    finally:
                        cap.release()
                    if ok:
                        encoded, buffer = cv2.imencode(".jpg", frame)
                        if encoded:
                            self.image_ready.emit(self.url, buffer.tobytes(), "YouTube video frame")
                            shown = True
                except Exception:
                    pass
        except Exception:
            pass
        if not shown:
            self.failed.emit(self.url)


class LiveWorker(QThread):
    preview = pyqtSignal(QtGui.QImage)
    failed = pyqtSignal(str)
    ready = pyqtSignal()
    hand_status = pyqtSignal(str)
    recording_finished = pyqtSignal(str)
    recording_error = pyqtSignal(str)

    def __init__(self, model, parent=None):
        super().__init__(parent)
        import queue
        self.model = model
        self.stopping = False
        self.commands = queue.SimpleQueue()

    def record_start(self, output):
        import time
        self.commands.put(('start', output, time.monotonic()))

    def record_stop(self):
        import time
        self.commands.put(('stop', None, time.monotonic()))

    def run(self):
        import cv2
        import time
        import queue
        import threading
        import tempfile
        cap = worker = None
        camera_lock = QLockFile(str(Path(tempfile.gettempdir()) / 'mp2mm-webcam.lock'))
        camera_lock.setStaleLockTime(0)
        condition = threading.Condition()
        halted = threading.Event()
        latest = [None, 0, 0.0]
        errors = []
        stop = Path(self.model).resolve().parent / '.pixel3d-live' / 'stop'

        def infer():
            session = recorder = None
            def finish_recording(now=None):
                if recorder is not None and recorder.active:
                    try:
                        output = recorder.finish(now)
                        if output:
                            self.recording_finished.emit(output)
                    except Exception as error:
                        self.recording_error.emit(str(error))
            try:
                from helper.live_capture import LivePoseSession
                from helper.webcam_recorder import WebcamRecorder
                session = LivePoseSession(self.model)
                recorder = WebcamRecorder(session.directory, publish=True,
                                          mapped_finger_bones=session.fingers.finger_bone_count)
                self.ready.emit()
                count = session.fingers.finger_bone_count
                self.hand_status.emit(f"Finger bones mapped: {count}/30" if count else
                                      "No finger bones in this model. Hand landmarks can be recorded, but the mesh cannot bend its fingers.")
                start = time.monotonic()
                sequence, last, detected, deadline, next_publish = 0, -1, False, 0.0, 0.0
                while not halted.is_set():
                    while True:
                        try:
                            command, output, when = self.commands.get_nowait()
                        except queue.Empty:
                            break
                        if command == 'start':
                            try:
                                recorder.start(output, when)
                            except Exception as error:
                                self.recording_error.emit(str(error))
                        elif command == 'stop':
                            finish_recording(when)
                    with condition:
                        if latest[1] == sequence or time.monotonic() < deadline:
                            condition.wait(timeout=0.02)
                            continue
                        frame, sequence, captured_at = latest
                    timestamp = max(last + 1, int((captured_at - start) * 1000))
                    last = timestamp
                    deadline = time.monotonic() + 1 / (24 if recorder.active else 15)
                    publish_frame = time.monotonic() >= next_publish
                    if publish_frame:
                        next_publish = time.monotonic() + 1 / 12
                    bones = session.process(frame, timestamp, publish_preview=publish_frame)
                    hands = session.manager.last_hands
                    if bool(hands) != detected:
                        detected = bool(hands)
                        self.hand_status.emit(f"Hands detected: {len(hands)}. Finger bones mapped: {count}/30" if hands else
                                              f"Hands not detected. Finger bones mapped: {count}/30")
                    if recorder.active and bones is not None and (bones or hands):
                        try:
                            from helper.hand_tracking import serialize_hands
                            recorder.add(bones, captured_at, serialize_hands(hands))
                        except Exception as error:
                            recorder.abort()
                            self.recording_error.emit(str(error))
            except Exception as error:
                errors.append(str(error))
                halted.set()
            finally:
                finish_recording()
                if session is not None:
                    session.close()
        try:
            if not camera_lock.tryLock(0):
                raise RuntimeError('A webcam session is already running. Stop it in Pixel3D first.')
            if sys.platform == 'win32':
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(0)
            else:
                cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError('The webcam could not be opened.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            worker = threading.Thread(target=infer, name='Webcam inference', daemon=True)
            worker.start()
            sequence, next_preview = 0, 0.0
            while not self.stopping and not halted.is_set() and not stop.exists():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('The webcam stopped delivering frames.')
                captured_at = time.monotonic()
                sequence += 1
                with condition:
                    latest[:] = frame, sequence, captured_at
                    condition.notify()
                if captured_at >= next_preview:
                    next_preview = captured_at + 1 / 20
                    height, width = frame.shape[:2]
                    if max(height, width) > 640:
                        scale = 640 / max(height, width)
                        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                           interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self.preview.emit(QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                                                   rgb.strides[0], QtGui.QImage.Format_RGB888).copy())
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            halted.set()
            with condition:
                condition.notify_all()
            if worker is not None:
                worker.join()
            if cap is not None:
                cap.release()
            camera_lock.unlock()
            if errors:
                self.failed.emit(errors[0])


class ConversionWorker(QThread):
    progress = pyqtSignal(int)
    result = pyqtSignal(bool, str)

    def __init__(self, model, source, output, settings, parent=None):
        super().__init__(parent)
        self.model, self.source, self.output = model, source, output
        self.settings = settings

    def run(self):
        manager = None
        try:
            from helper.mediapipe_to_mixamo import MediapipeManager, mediapipe_to_mixamo
            complexity, confidence, visibility, limit, hips, preview, stride, hands = self.settings
            manager = MediapipeManager(complexity, confidence)
            manager.min_visibility, manager.max_frame_num = visibility, limit
            manager.is_hips_move, manager.is_show_result = hips, preview
            manager.frame_stride = stride
            manager.enable_hands = hands
            manager.progress = self.progress.emit
            ok, data = mediapipe_to_mixamo(manager, self.model, self.source)
            if not ok:
                self.result.emit(False, str(data))
                return
            with open(self.output, 'w', encoding='utf-8') as f:
                f.write(json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False))
            self.result.emit(True, self.output)
        except Exception as error:
            self.result.emit(False, str(error))
        finally:
            if manager is not None:
                manager.close()

# %%
class WindowClass(QMainWindow, Ui_Dialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MP2MM")
        self.setupUi(self)
        self.statusBar().showMessage('Ready')

        self.setMinimumSize(640, 390)
        self.resize(720, 440)
        self.setCentralWidget(self.frame)
        self.preview_worker = None
        self.live_worker = None
        self.live_auto = False
        self.preview_cache = OrderedDict()
        self.preview_closing = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.start_youtube_preview)
        self.setup_input_output()
        self.add_cmb_item("youtube URL", self.cmb_gif)
        self.is_converting = False

        self.btn_add_model.adjustSize()
        # 버튼에 기능을 연결하는 코드
        self.btn_add_model.clicked.connect(self.add_model_path)
        self.btn_add_gif.clicked.connect(self.add_gif_path)
        self.btn_add_output.clicked.connect(self.add_output_path)
        self.btn_convert.clicked.connect(self.convert)
        # self.cmb_gif.currentIndexChanged.connect(self.show_gif)
        self.h_slider_min_visibility.valueChanged.connect(
            self.set_lbl_min_visibility)
        self.h_slider_model_complexity.valueChanged.connect(
            self.set_lbl_model_complexity)
        self.h_slider_max_frame_num.valueChanged.connect(
            self.set_lbl_max_frame_num)
        self.h_slider_min_detection_confidence.valueChanged.connect(
            self.set_lbl_min_detection_confidence)
        self.mp_manager = None

    def setup_input_output(self):
        self.tabWidget.removeTab(1)
        self.tabWidget.removeTab(0)
        page = QWidget()
        layout = QGridLayout(page)
        for row, label, combo, button in (
            (0, "Model binding JSON", self.cmb_model, self.btn_add_model),
            (1, "Source image / video", self.cmb_gif, self.btn_add_gif),
            (3, "Output JSON", self.cmb_output, self.btn_add_output),
        ):
            layout.addWidget(QLabel(label), row, 0)
            layout.addWidget(combo, row, 1)
            layout.addWidget(button, row, 2)
        self.cmb_output.setEditable(True)
        self.btn_add_output.setText("Save as…")
        layout.addWidget(QLabel("YouTube URL"), 2, 0)
        layout.addWidget(self.line_link, 2, 1, 1, 2)
        self.source_preview = QLabel("Select a source to preview")
        self.source_preview.setAlignment(Qt.AlignCenter)
        self.source_preview.setMinimumHeight(110)
        layout.addWidget(self.source_preview, 4, 0, 1, 3)
        layout.addWidget(QLabel("Analyze every N frames"), 5, 0)
        self.frame_stride = QSpinBox()
        self.frame_stride.setRange(1, 10)
        self.frame_stride.setValue(1)
        self.frame_stride.setToolTip("Higher values convert faster using interpolation between analyzed frames.")
        layout.addWidget(self.frame_stride, 5, 1)
        self.track_hands = QCheckBox("Track individual fingers")
        self.track_hands.setChecked(True)
        layout.addWidget(self.track_hands, 6, 0, 1, 3)
        self.record_button = QPushButton("Start recording", self.frame)
        self.record_button.hide()
        self.record_button.setEnabled(False)
        self.record_button.clicked.connect(self.toggle_recording)
        self.is_recording = False
        self.cmb_gif.currentTextChanged.connect(self.preview_source)
        self.line_link.textChanged.connect(self.youtube_link_changed)
        self.tabWidget.insertTab(0, page, "Input / Output")
        self.tabWidget.setCurrentIndex(0)

    def configure_live_mode(self):
        # Pixel3D owns the webcam session. Keep only its recording controls here.
        self.live_auto = True
        self.setWindowTitle("MP2MM - Webcam recording")
        self.tabWidget.hide()
        panel = QWidget(self.frame)
        layout = QGridLayout(panel)
        layout.addWidget(QLabel("Webcam preview"), 0, 0)
        self.source_preview.setMinimumHeight(240)
        layout.addWidget(self.source_preview, 1, 0)
        layout.addWidget(self.record_button, 2, 0)
        self.record_button.show()
        self.hand_info = QLabel("Waiting for hand detection…")
        self.hand_info.setWordWrap(True)
        layout.addWidget(self.hand_info, 3, 0)
        layout.addWidget(QLabel("Use Stop webcam in Pixel3D to end the session."), 4, 0)
        self.verticalLayout.addWidget(panel)
        self.source_preview.setText("Starting webcam…")

    def start_live(self):
        # Only Pixel3D starts a webcam session, via --live.
        if not self.live_auto or self.live_worker is not None:
            return
        model = self.cmb_model.currentText().strip()
        if not os.path.isfile(model) or self.is_converting:
            self.statusBar().showMessage("Select a model binding JSON before starting the webcam.")
            return
        self.live_worker = LiveWorker(model, self)
        self.live_worker.ready.connect(lambda: self.record_button.setEnabled(True))
        self.live_worker.hand_status.connect(self.hand_info.setText)
        self.live_worker.preview.connect(self.show_live_preview)
        self.live_worker.recording_finished.connect(self.recording_finished)
        self.live_worker.recording_error.connect(self.recording_error)
        self.live_worker.failed.connect(lambda message: self.statusBar().showMessage("Webcam: " + message))
        self.live_worker.finished.connect(self.live_finished)
        self.record_button.setEnabled(False)
        self.btn_convert.setEnabled(False)
        self.live_worker.start()

    def toggle_recording(self):
        if self.live_worker is None:
            return
        if self.is_recording:
            self.live_worker.record_stop()
            self.is_recording = False
            self.record_button.setText("Start recording")
            self.record_button.setEnabled(False)
            self.statusBar().showMessage("Saving recording…")
            return
        default = self.cmb_output.currentText().strip() or "webcam-animation.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save webcam animation", default, "JSON (*.json)")
        if not path:
            return
        if Path(path).resolve() == Path(self.cmb_model.currentText()).resolve():
            self.statusBar().showMessage("Choose an output different from the model JSON.")
            return
        self.live_worker.record_start(path)
        self.is_recording = True
        self.record_button.setText("Stop recording")
        self.statusBar().showMessage("Recording webcam animation…")

    def recording_finished(self, path):
        self.is_recording = False
        self.record_button.setText("Start recording")
        self.record_button.setEnabled(self.live_worker is not None)
        self.statusBar().showMessage("Recording saved: " + path)

    def recording_error(self, message):
        self.is_recording = False
        self.record_button.setText("Start recording")
        self.record_button.setEnabled(self.live_worker is not None)
        self.statusBar().showMessage("Recording failed: " + message)

    def show_live_preview(self, image):
        size = self.source_preview.size()
        self.source_preview.setPixmap(QtGui.QPixmap.fromImage(image).scaled(
            size, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def live_finished(self):
        worker, self.live_worker = self.live_worker, None
        if worker:
            worker.deleteLater()
        self.is_recording = False
        self.record_button.setText("Start recording")
        self.record_button.setEnabled(False)
        self.btn_convert.setEnabled(True)
        if self.preview_closing or self.live_auto:
            QTimer.singleShot(0, self.close)

    def preview_source(self, path):
        self.cmb_gif.setToolTip(path)
        self.source_preview.clear()
        self.preview_timer.stop()
        if path.casefold() == "youtube url":
            self.queue_youtube_preview()
            return
        if not os.path.isfile(path):
            self.source_preview.setText("Enter the source URL above.")
            return
        image = QtGui.QImage(path) if Path(path).suffix.lower() in ('.png', '.gif', '.jpg', '.jpeg') else QtGui.QImage()
        if image.isNull():
            try:
                import cv2
                cap = cv2.VideoCapture(path)
                ok, frame = cap.read()
                cap.release()
                if ok:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
            except Exception:
                pass
        if image.isNull():
            self.source_preview.setText(Path(path).name)
        else:
            self.source_preview.setPixmap(QtGui.QPixmap.fromImage(image).scaled(240, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def current_youtube_url(self):
        if self.cmb_gif.currentText().strip().casefold() != "youtube url":
            return ""
        url = self.line_link.text().strip()
        return url if is_youtube_url(url) else ""

    def youtube_link_changed(self, text):
        if is_youtube_url(text.strip()):
            index = self.cmb_gif.findText("youtube URL", Qt.MatchFixedString)
            if index >= 0 and self.cmb_gif.currentIndex() != index:
                self.cmb_gif.setCurrentIndex(index)
        self.queue_youtube_preview()

    def queue_youtube_preview(self, *_):
        self.preview_timer.stop()
        if self.preview_closing or self.cmb_gif.currentText().strip().casefold() != "youtube url":
            return
        url = self.current_youtube_url()
        self.source_preview.clear()
        if not url:
            self.source_preview.setText("Paste a YouTube video URL to preview.")
            return
        if url in self.preview_cache:
            data, label = self.preview_cache[url]
            self.show_youtube_image(url, data, label)
            return
        self.source_preview.setText("Loading YouTube preview…")
        self.preview_timer.start(800)

    def start_youtube_preview(self):
        url = self.current_youtube_url()
        if self.preview_closing or not url or url in self.preview_cache or self.preview_worker:
            return
        self.preview_worker = YouTubePreviewWorker(url, self)
        self.preview_worker.image_ready.connect(self.show_youtube_image)
        self.preview_worker.failed.connect(self.youtube_preview_failed)
        self.preview_worker.finished.connect(self.youtube_preview_finished)
        self.preview_worker.start()

    def show_youtube_image(self, url, data, label):
        pixmap = QtGui.QPixmap()
        if not pixmap.loadFromData(data):
            if self.current_youtube_url() == url:
                self.source_preview.setText("Preview image could not be decoded.")
            return
        self.preview_cache[url] = (data, label)
        self.preview_cache.move_to_end(url)
        while len(self.preview_cache) > 8:
            self.preview_cache.popitem(last=False)
        if self.current_youtube_url() == url:
            self.source_preview.setPixmap(pixmap.scaled(240, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.source_preview.setToolTip(label)

    def youtube_preview_failed(self, url):
        if self.current_youtube_url() == url:
            self.source_preview.setText("Preview unavailable. Check the URL or try conversion.")

    def youtube_preview_finished(self):
        worker = self.preview_worker
        self.preview_worker = None
        if worker:
            previous_url = worker.url
            worker.deleteLater()
            if self.preview_closing:
                QTimer.singleShot(0, self.close)
            elif self.current_youtube_url() and self.current_youtube_url() != previous_url:
                self.preview_timer.start(0)

    def closeEvent(self, event):
        if self.live_worker is not None:
            self.preview_closing = True
            self.live_worker.stopping = True
            event.ignore()
            return
        if self.is_converting:
            self.statusBar().showMessage("Conversion is running. Please wait before closing.")
            event.ignore()
            return
        if self.preview_worker is not None:
            self.preview_closing = True
            self.preview_timer.stop()
            event.ignore()
            return
        if self.mp_manager is not None:
            self.mp_manager.close()
        super().closeEvent(event)

    def set_lbl_min_visibility(self):
        self.lbl_slider_min_visibility.setText(
            str(self.h_slider_min_visibility.value()))

    def set_lbl_model_complexity(self):
        self.lbl_slider_model_complexity.setText(
            str(self.h_slider_model_complexity.value()))

    def set_lbl_max_frame_num(self):
        self.lbl_slider_max_frame_num.setText(
            str(self.h_slider_max_frame_num.value()))

    def set_lbl_min_detection_confidence(self):
        self.lbl_slider_min_detection_confidence.setText(
            str(self.h_slider_min_detection_confidence.value()))



    def add_model_path(self):
        self.add_cmb_item_from_dialog(
            "Add Model Json File", "./", "Json (*.json)", self.cmb_model)

    def add_gif_path(self):
        self.add_cmb_item_from_dialog(
            "Add PNG, GIF or Video", "./",
            "Image / GIF / Video (*.png *.gif *.mp4 *.avi *.mov *.mkv *.webm *.m4v *.wmv *.mpeg *.mpg);;All files (*.*)",
            self.cmb_gif)

    def add_output_path(self):
        current = self.cmb_output.currentText().strip()
        if not current:
            source = self.cmb_gif.currentText().strip()
            current = str(Path(source).with_suffix('.json')) if os.path.isfile(source) else "animation.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save animation JSON", current, "JSON (*.json)")
        if path:
            self.add_cmb_item(os.path.abspath(path), self.cmb_output)
        
    def set_mp_manager(self):
            if self.mp_manager is None:
                from helper.mediapipe_to_mixamo import MediapipeManager
                self.mp_manager = MediapipeManager()
            self.mp_manager.set_key(min_detection_confidence= self.h_slider_min_detection_confidence.value()/100.0,
                                    model_complexity= self.h_slider_model_complexity.value())

            self.mp_manager.min_visibility = self.h_slider_min_visibility.value()/100.0
            self.mp_manager.max_frame_num = self.h_slider_max_frame_num.value()
            self.mp_manager.is_hips_move = self.chk_is_move.isChecked()
            self.mp_manager.is_show_result = self.chk_is_show_result.isChecked()
    def convert(self):
        if self.is_converting:
            return
        if self.cmb_model.currentIndex() == -1:
            self.statusBar().showMessage('Choose a model binding-pose JSON first.')
            return
        if self.cmb_gif.currentIndex() == -1:
            self.statusBar().showMessage('Choose a YouTube URL or a PNG/GIF/video file first.')
            return

        model_path = self.cmb_model.currentText().strip()
        if not os.path.isfile(model_path):
            self.statusBar().showMessage('The selected model JSON file was not found.')
            return
        gif_path = self.cmb_gif.currentText().strip()
        if gif_path.casefold() == "youtube url":
            gif_path = self.line_link.text().strip()
            if not gif_path:
                self.statusBar().showMessage('Paste a YouTube URL into the link field.')
                return
            if not gif_path.lower().startswith(('https://', 'http://')):
                self.statusBar().showMessage('The YouTube URL must start with http:// or https://.')
                return
        elif not os.path.isfile(gif_path):
            self.statusBar().showMessage('The selected GIF/video file was not found.')
            return

        if not self.cmb_output.currentText().strip():
            self.add_output_path()
        output_path = self.cmb_output.currentText().strip()
        if not output_path:
            return
        if not Path(output_path).suffix:
            output_path += '.json'
            self.cmb_output.setEditText(output_path)
        if os.path.normcase(os.path.abspath(output_path)) == os.path.normcase(os.path.abspath(model_path)):
            self.statusBar().showMessage('Choose a different output file so the model JSON is preserved.')
            return

        self.is_converting = True
        self.btn_convert.setEnabled(False)
        self.statusBar().showMessage('Converting...')
        settings = (self.h_slider_model_complexity.value(),
                    self.h_slider_min_detection_confidence.value() / 100.0,
                    self.h_slider_min_visibility.value() / 100.0,
                    self.h_slider_max_frame_num.value(),
                    self.chk_is_move.isChecked(), self.chk_is_show_result.isChecked(),
                    self.frame_stride.value(), self.track_hands.isChecked())
        self.worker = ConversionWorker(model_path, gif_path, output_path, settings, self)
        self.worker.progress.connect(lambda n: self.statusBar().showMessage(f'Converting frame {n}...'))
        self.worker.result.connect(self.conversion_result)
        self.worker.finished.connect(self.conversion_finished)
        self.worker.start()

    def conversion_result(self, ok, message):
        self.statusBar().showMessage('Saved: ' + message if ok else 'Conversion failed: ' + message)

    def conversion_finished(self):
        self.is_converting = False
        self.btn_convert.setEnabled(True)
        self.worker.deleteLater()
        self.worker = None

    def add_cmb_item(self, item, cmb):
        cmb.addItem(item)
        cmb.setCurrentIndex(cmb.count() - 1)

    def add_cmb_item_from_dialog(self, title, path, filter, cmb, is_save=False):
        fname = self.show_dialog(title, path, filter, is_save)
        if fname != '':
            self.add_cmb_item(os.path.abspath(fname), cmb)

    # filter: "Images (*.png *.xpm .jpg);;Text files (.txt);;XML files (*.xml)"
    def show_dialog(self, title, path, filter, is_save=False):
        if not is_save:
            fname = QFileDialog.getOpenFileName(self, title, path, filter)
        else:
            fname = QFileDialog.getSaveFileName(self, title, path, filter)
        return fname[0]
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mediapipe To Mixamo')
    parser.add_argument(
        '--arg1', help='model binding pose json data (Pixel3D: Export model)', default=None)
    parser.add_argument('--arg2', help='output path', default=None)

    parser.add_argument("--live", action="store_true", help="Start webcam preview for Pixel3D")
    args = parser.parse_args()
    model_path = args.arg1
    output_path = args.arg2

    app = QApplication(sys.argv)
    myWindow = WindowClass()
    if(model_path != None):
        myWindow.add_cmb_item(os.path.abspath(model_path), myWindow.cmb_model)
    if(output_path != None):
        myWindow.add_cmb_item(os.path.abspath(output_path), myWindow.cmb_output)
    myWindow.show()
    if args.live:
        myWindow.configure_live_mode()
        QTimer.singleShot(0, myWindow.start_live)
    app.exec_()
