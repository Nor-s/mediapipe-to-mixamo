"""Webcam pose retargeting for the Pixel3D live preview."""
import json
import os
from pathlib import Path
import time

from helper.mediapipe_to_mixamo import (
    MediapipeManager, ModelNode, Mixamo, find_hips, build_retarget_tree,
    parent_transform_for, get_mixamo_name_idx_map, get_name_idx_map,
    get_mixamo_name_mediapipe_name_map, detect_pose_to_glm_pose,
    CachedPoseRetargeter,
)
from helper.pose_constraints import constrain_body
from helper.hand_tracking import FingerRetargeter


class LivePoseSession:
    def __init__(self, model_path):
        with open(model_path, encoding='utf-8') as f:
            model = json.load(f)
        found, hips = find_hips(model['node'])
        if not found:
            raise ValueError('The selected model has no recognizable Hips bone.')
        self.indices = get_mixamo_name_idx_map()
        self.root = ModelNode()
        self.root.set_mixamo(hips, self.indices, parent_transform_for(model['node'], hips))
        if not self.root.find_child(Mixamo.Spine.name) or not self.root.find_child(Mixamo.LeftUpLeg.name):
            tree = build_retarget_tree(model['node'])
            if tree is None:
                raise ValueError('The model skeleton cannot be mapped.')
            self.root = ModelNode()
            self.root.set_mixamo(tree, self.indices)
        if not self.root.find_child(Mixamo.Spine.name) or not self.root.find_child(Mixamo.LeftUpLeg.name):
            raise ValueError('The model needs recognizable spine and hip joints.')
        self.retarget = CachedPoseRetargeter(self.root, model['node'])
        self.fingers = FingerRetargeter(model['node'])
        mp_indices = get_name_idx_map()
        self.mapping = {mp_indices[mp_name]: self.indices[name]
                        for name, mp_name in get_mixamo_name_mediapipe_name_map().items()}
        self.manager = MediapipeManager(model_complexity=0)
        self.manager.hand_interval_ms = 80
        self.directory = Path(model_path).resolve().parent / '.pixel3d-live'
        self.directory.mkdir(exist_ok=True)

    def process(self, frame, timestamp, publish_preview=True):
        import cv2
        height, width = frame.shape[:2]
        if max(height, width) > 640:
            scale = 640 / max(height, width)
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        _, joints, _, _, _ = detect_pose_to_glm_pose(self.manager, frame, self.mapping, timestamp)
        if joints[0] is None and not self.manager.last_hands:
            return None
        import glm
        bones = []
        if joints[0] is not None:
            constrain_body(joints)
            self.root.calc_animation(joints, self.indices, hand_landmarks=self.manager.last_hands)
            bones = self.retarget(glm.vec3(0))
        self.fingers.apply(bones, self.manager.last_hands)
        if not publish_preview:
            return bones
        data = {'fileName': 'webcam', 'duration': 1, 'ticksPerSecond': 30,
                'transformSpace': 'localDelta', 'frames': [{'time': 0, 'bones': bones}]}
        temporary = self.directory / 'pose.frame.tmp'
        with temporary.open('w', encoding='utf-8') as f:
            json.dump(data, f, separators=(',', ':'), allow_nan=False)
        # Readers open only the completed file. Windows may briefly hold it open.
        for attempt in range(4):
            try:
                os.replace(temporary, self.directory / 'pose.frame')
                return bones
            except PermissionError:
                if attempt == 3:
                    return bones
                time.sleep(0.005)

    def close(self):
        self.manager.close()
        for name in ('pose.frame', 'pose.frame.tmp'):
            try:
                (self.directory / name).unlink(missing_ok=True)
            except OSError:
                pass
