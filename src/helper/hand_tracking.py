"""MediaPipe hand tracking and finger-local rotation retargeting."""
from pathlib import Path
import re
import glm
from helper.gizmo import Gizmo
from helper.model_node import (calc_transform, limit_rotation, pixel3d_json_to_glm_vec,
                               pixel3d_json_to_glm_quat, glm_quat_to_json,
                               glm_vec3_to_json)


def palm_basis(wrist, index, pinky):
    x = index - pinky
    if glm.length(x) < 1e-7:
        return None
    x = glm.normalize(x)
    y = (index + pinky) * 0.5 - wrist
    y -= x * glm.dot(x, y)
    if glm.length(y) < 1e-7:
        return None
    y = glm.normalize(y)
    return glm.mat3(x, y, glm.cross(x, y))


def hand_bone_role(name):
    """Recognize Mixamo, Blender and common side-suffixed finger names."""
    raw = name.rsplit(':', 1)[-1].casefold().replace('mixamorig', '')
    tokens = [t for t in re.split(r'[^a-z0-9]+', raw) if t]
    compact = ''.join(tokens)
    side = None
    for full, short in [('left', 'l'), ('right', 'r')]:
        if compact.startswith(full):
            side, compact = full, compact[len(full):]
            break
        if compact.endswith(full):
            side, compact = full, compact[:-len(full)]
            break
        if tokens and tokens[-1] == short:
            side, compact = full, compact[:-1]
            break
    if side is None:
        return None
    if compact in ('hand', 'wrist'):
        return side + 'hand'
    if compact.startswith('hand'):
        compact = compact[4:]
    match = re.fullmatch(r'(thumb|index|middle|ring|pinky|pinkie|little)(?:0*([1-4])|proximal|intermediate|distal|metacarpal)', compact)
    if not match:
        return None
    finger = {'little': 'pinky', 'pinkie': 'pinky'}.get(match.group(1), match.group(1))
    suffix = compact[len(match.group(1)):]
    joint = int(match.group(2)) if match.group(2) else {
        'proximal': 1, 'intermediate': 2, 'distal': 3, 'metacarpal': 0}[suffix]
    return side + 'hand' + finger + str(joint) if 1 <= joint <= 3 else None


def serialize_hands(hands):
    """MediaPipe hand-relative world landmarks, converted to Y-up coordinates."""
    return {side: [{'x': float(p.x), 'y': float(p.y), 'z': float(p.z)} for p in points]
            for side, points in hands.items()}


class HandTracker:
    def __init__(self, model_path):
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.task = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2))

    def detect(self, rgb, timestamp, pose):
        import mediapipe as mp
        result = self.task.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
        available = {}
        if pose.pose_landmarks:
            wrists = pose.pose_landmarks[0]
            for side, index in [('Left', 15), ('Right', 16)]:
                point = wrists[index]
                if getattr(point, 'visibility', 1.0) is None or getattr(point, 'visibility', 1.0) >= 0.35:
                    available[side] = glm.vec2(point.x, point.y)
        hands = {}
        for index, (image_points, world_points) in enumerate(zip(result.hand_landmarks, result.hand_world_landmarks)):
            wrist = glm.vec2(image_points[0].x, image_points[0].y)
            candidates = {s: p for s, p in available.items() if s not in hands}
            side = min(candidates, key=lambda s: glm.distance(wrist, candidates[s])) if candidates else None
            if side is None or glm.distance(wrist, candidates[side]) > 0.30:
                # Tasks handedness assumes a mirrored selfie image. Our inputs
                # are unmirrored OpenCV frames.
                categories = result.handedness[index] if index < len(result.handedness) else []
                label = categories[0].category_name if categories else ''
                side = {'Left': 'Right', 'Right': 'Left'}.get(label)
                if side in hands:
                    side = None
            if side is None:
                continue
            hands[side] = [glm.vec3(p.x, -p.y, -p.z) for p in world_points]
        return hands

    def close(self):
        self.task.close()


class FingerRetargeter:
    def __init__(self, root):
        self.nodes = {}
        def visit(node, parent):
            local = calc_transform(pixel3d_json_to_glm_vec(node['position']),
                                   pixel3d_json_to_glm_quat(node['rotation']),
                                   pixel3d_json_to_glm_vec(node['scale']))
            world = parent * local
            name = hand_bone_role(node['name'])
            if name:
                self.nodes.setdefault(name, (node['name'], world))
            for child in node.get('child', []):
                visit(child, world)
        visit(root, glm.mat4(1))

    @property
    def finger_bone_count(self):
        return sum(1 for name in self.nodes if not name.endswith('hand'))

    def apply(self, bones, hands):
        for side, points in hands.items():
            prefix = side.lower() + 'hand'
            wrist = self.nodes.get(prefix)
            # Some rigs omit the pinky or index chain. Use another pair
            # of palm knuckles when possible.
            pairs = [('index', 5), ('pinky', 17), ('middle', 9), ('ring', 13)]
            knuckles = [(self.nodes[prefix + finger + '1'], landmark)
                        for finger, landmark in pairs if prefix + finger + '1' in self.nodes]
            if not wrist or len(knuckles) < 2:
                continue
            pos = lambda node: glm.vec3(node[1][3])
            first, second = knuckles[:2]
            target_basis = palm_basis(pos(wrist), pos(first[0]), pos(second[0]))
            source_basis = palm_basis(points[0], points[first[1]], points[second[1]])
            if target_basis is None or source_basis is None:
                continue
            align = target_basis * glm.transpose(source_basis)
            for finger, start in [('thumb', 1), ('index', 5), ('middle', 9), ('ring', 13), ('pinky', 17)]:
                parent_rotation = glm.quat(1, 0, 0, 0)
                for joint in range(1, 4):
                    node = self.nodes.get(prefix + finger + str(joint))
                    if node is None:
                        break
                    child = self.nodes.get(prefix + finger + str(joint + 1))
                    if child is None:
                        previous = self.nodes.get(prefix + finger + str(joint - 1))
                        if joint != 3 or previous is None:
                            break
                        direction = pos(node) - pos(previous)
                    else:
                        direction = pos(child) - pos(node)
                    target = align * (points[start + joint] - points[start + joint - 1])
                    if min(glm.length(direction), glm.length(target)) < 1e-7:
                        continue
                    current = parent_rotation * glm.normalize(direction)
                    correction = glm.quat_cast(glm.mat3(Gizmo._align(current, glm.normalize(target))))
                    axes = [glm.normalize(glm.vec3(node[1][i])) for i in range(3)]
                    bind_rotation = glm.quat_cast(glm.mat3(*axes))
                    local = glm.normalize(glm.inverse(bind_rotation) * glm.inverse(parent_rotation)
                                          * correction * parent_rotation * bind_rotation)
                    local = limit_rotation(local, 55 if finger == 'thumb' else 70)
                    # Replace the coarse pose estimate for this finger bone.
                    bones[:] = [b for b in bones if b['name'] != node[0]]
                    bones.append({'name': node[0], 'rotation': glm_quat_to_json(local),
                                  'position': glm_vec3_to_json(glm.vec3(0)),
                                  'scale': glm_vec3_to_json(glm.vec3(1))})
                    parent_rotation = glm.normalize(parent_rotation * bind_rotation * local * glm.inverse(bind_rotation))
