"""Streaming webcam animation recording with real elapsed-time timestamps."""
import json
import math
import os
from pathlib import Path
import time
import uuid


class WebcamRecorder:
    def __init__(self, live_directory, fps=30, publish=True, mapped_finger_bones=0):
        self.directory = Path(live_directory)
        self.fps = fps
        self.publish = publish
        self.mapped_finger_bones = mapped_finger_bones
        self.stream = None
        self.count = 0
        self.last_bones = None
        self.last_tick = -1
        self.last_hands = None

    @property
    def active(self):
        return self.stream is not None

    def start(self, output, now=None):
        if self.active:
            raise RuntimeError('Recording is already running.')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.output = Path(output).resolve()
        if self.output.parent == self.directory.resolve():
            raise ValueError('Choose a save location outside the temporary webcam folder.')
        self.start_time = time.monotonic() if now is None else now
        self.temp = self.output.with_name(self.output.name + '.' + uuid.uuid4().hex + '.tmp')
        self.stream = self.temp.open('w', encoding='utf-8')
        self.stream.write('{"fileName":"webcam","transformSpace":"localDelta","ticksPerSecond":' +
                          str(self.fps) + ',"handLandmarkSpace":"handRelativeMetersYUpZForward",'
                          '"mappedFingerBones":' + str(self.mapped_finger_bones) + ',"frames":[')
        self.count, self.last_tick, self.last_bones = 0, -1, None

    def _frame(self, tick, bones, hands=None):
        if self.count:
            self.stream.write(',')
        frame = {'time': tick, 'bones': bones}
        if hands:
            frame['hands'] = hands
        json.dump(frame, self.stream, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        self.count += 1
        self.last_tick = tick
        self.last_bones = bones
        self.last_hands = hands

    def add(self, bones, now=None, hands=None):
        if not self.active or (not bones and not hands):
            return
        now = time.monotonic() if now is None else now
        tick = max(0, round((now - self.start_time) * self.fps))
        if tick <= self.last_tick:
            return
        if not self.count and tick > 0:
            self._frame(0, bones, hands)
        self._frame(tick, bones, hands)

    def finish(self, now=None):
        if not self.active:
            return None
        now = time.monotonic() if now is None else now
        try:
            if not self.count:
                raise ValueError('No body or hand pose was detected during recording.')
            duration = max(1, math.ceil(max(0, now - self.start_time) * self.fps), self.last_tick + 1)
            if duration > self.last_tick + 1:
                self._frame(duration - 1, self.last_bones, self.last_hands)
            self.stream.write('],"duration":' + str(duration) + '}')
            self.stream.close()
            self.stream = None
            # The completed user-selected file is the sole animation file.
            os.replace(self.temp, self.output)
            if self.publish:
                # Pixel3D receives only a UTF-8 path to that file.
                marker = self.directory / 'recording.ready'
                marker_temp = self.directory / ('ready-' + uuid.uuid4().hex + '.tmp')
                try:
                    marker_temp.write_text(str(self.output), encoding='utf-8')
                    os.replace(marker_temp, marker)
                except OSError as error:
                    raise RuntimeError(f'Animation saved to {self.output}, but Pixel3D notification failed: {error}') from error
                finally:
                    marker_temp.unlink(missing_ok=True)
            return str(self.output)
        finally:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.temp.unlink(missing_ok=True)

    def abort(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
            self.temp.unlink(missing_ok=True)
