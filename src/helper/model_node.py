import glm
from helper.gizmo import Gizmo
import math
from helper.mixamo import Mixamo
from helper.mixamo import mixamo_role_from_name
import copy


def limit_rotation(rotation, degrees):
    """Limit a local delta to the joint's comfortable range."""
    q = glm.normalize(rotation)
    if q.w < 0:
        q = -q
    angle = 2 * math.acos(max(-1.0, min(1.0, q.w)))
    limit = math.radians(degrees)
    return glm.normalize(glm.slerp(glm.quat(1, 0, 0, 0), q, limit / angle)) if angle > limit else q


def find_2d_angle(cx, cy, ex, ey):
    dy = ey - cy
    dx = ex - cx
    theta = math.atan2(dy, dx)
    return theta


def pixel3d_json_to_glm_vec(pixel3d_json):
    return glm.vec3(pixel3d_json['x'], pixel3d_json['y'], pixel3d_json['z'])


def pixel3d_json_to_glm_quat(pixel3d_json):
    return glm.quat(w=pixel3d_json['w'], x=pixel3d_json['x'], y=pixel3d_json['y'], z=pixel3d_json['z'])


def glm_vec3_to_json(vec):
    return {"x": vec.x, "y": vec.y, "z": vec.z}


def glm_quat_to_json(quat):
    return {"w": quat.w, "x": quat.x, "y": quat.y, "z": quat.z}


def check_quat_isnan(quat):
    if math.isnan(quat.x):
        quat.x = 0.0
    if math.isnan(quat.w):
        quat.w = 1.0
    if math.isnan(quat.y):
        quat.y = 0.0
    if math.isnan(quat.z):
        quat.z = 0.0


def check_vec3_isnan(vec, num=0.0):
    if math.isnan(vec.x):
        vec.x = num
    if math.isnan(vec.y):
        vec.y = num
    if math.isnan(vec.z):
        vec.z = num


def decompose(matrix: glm.mat4):
    scale = glm.vec3()
    rotation = glm.quat()
    translation = glm.vec3()
    skew = glm.vec3()
    perspective = glm.vec4()
    glm.decompose(matrix, scale, rotation, translation, skew, perspective)
    check_quat_isnan(rotation)
    check_vec3_isnan(scale, 1.0)
    check_vec3_isnan(translation, 0.0)
    return [translation, rotation, scale]


def calc_transform(position, rotation, scale):
    pos = glm.translate(glm.mat4(1.0), position)
    rot = pos * glm.mat4(rotation)
    return glm.scale(rot, scale)


def parent_transform_for(root, target, parent=None):
    """Find the full transform above a joint, including FBX root nodes."""
    if parent is None:
        parent = glm.mat4(1.0)
    if root is target:
        return parent
    local = calc_transform(pixel3d_json_to_glm_vec(root['position']),
                           pixel3d_json_to_glm_quat(root['rotation']),
                           pixel3d_json_to_glm_vec(root['scale']))
    for child in root.get('child', []):
        result = parent_transform_for(child, target, parent * local)
        if result is not None:
            return result
    return None


def retarget_pose_to_model(virtual_root, model_root, world_offset=None):
    """Convert the virtual pose back into deltas in the actual FBX hierarchy.

    Control rigs often have hips and deform joints in separate branches.
    Applying virtual-parent rotations directly to those branches tears the mesh.
    """
    deformation = {}
    offset = glm.translate(glm.mat4(1), world_offset if world_offset is not None else glm.vec3(0))

    def collect(node, bind_parent, pose_parent):
        local = node.get_transform()
        bind = bind_parent * local
        pose = pose_parent * local * node.tmp_transform
        if abs(glm.determinant(bind)) > 1e-10:
            deformation[node.name] = offset * pose * glm.inverse(bind)
        for child in node.child:
            collect(child, bind, pose)

    collect(virtual_root, glm.mat4(1), glm.mat4(1))
    # Some FBX rigs place the hip control and deform joints in separate
    # branches. Move their common ancestor too, so rigid attachments and
    # unmapped helper joints follow the body rather than remaining at rest.
    paths = []
    def find_paths(node, path):
        path = path + [node]
        if node['name'] in deformation:
            paths.append(path)
        for child in node.get('child', []):
            find_paths(child, path)
    find_paths(model_root, [])
    if paths and virtual_root.name in deformation:
        common = model_root
        for nodes in zip(*paths):
            if any(node is not nodes[0] for node in nodes):
                break
            common = nodes[0]
        deformation.setdefault(common['name'], deformation[virtual_root.name])
    result = []

    def apply(node, bind_parent, pose_parent):
        local = calc_transform(pixel3d_json_to_glm_vec(node['position']),
                               pixel3d_json_to_glm_quat(node['rotation']),
                               pixel3d_json_to_glm_vec(node['scale']))
        bind = bind_parent * local
        pose = pose_parent * local
        desired_delta = deformation.get(node['name'])
        if desired_delta is not None and abs(glm.determinant(local)) > 1e-10 and abs(glm.determinant(pose_parent)) > 1e-10:
            pose = desired_delta * bind
            delta = glm.inverse(local) * glm.inverse(pose_parent) * pose
            t, r, s = decompose(delta)
            r = glm.normalize(r)
            result.append({'name': node['name'], 'position': glm_vec3_to_json(t),
                           'rotation': glm_quat_to_json(r), 'scale': glm_vec3_to_json(s)})
        for child in node.get('child', []):
            apply(child, bind, pose)

    apply(model_root, glm.mat4(1), glm.mat4(1))
    return result


class CachedPoseRetargeter:
    """Reuse the model's bind matrices and hierarchy for every video frame."""

    def __init__(self, virtual_root, model_root):
        self.virtual = []
        self.model = []
        names = set()

        def prepare_virtual(node, parent, bind_parent):
            local = node.get_transform()
            bind = bind_parent * local
            index = len(self.virtual)
            inv_bind = glm.inverse(bind) if abs(glm.determinant(bind)) > 1e-10 else None
            self.virtual.append((node, parent, local, inv_bind))
            names.add(node.name)
            for child in node.child:
                prepare_virtual(child, index, bind)

        prepare_virtual(virtual_root, -1, glm.mat4(1))
        paths = []

        def prepare_model(node, parent, bind_parent, path):
            local = calc_transform(pixel3d_json_to_glm_vec(node['position']),
                                   pixel3d_json_to_glm_quat(node['rotation']),
                                   pixel3d_json_to_glm_vec(node['scale']))
            bind = bind_parent * local
            index = len(self.model)
            inv_local = glm.inverse(local) if abs(glm.determinant(local)) > 1e-10 else None
            self.model.append((node['name'], parent, local, inv_local, bind))
            path = path + [index]
            if node['name'] in names:
                paths.append(path)
            for child in node.get('child', []):
                prepare_model(child, index, bind, path)

        prepare_model(model_root, -1, glm.mat4(1), [])
        self.common_name = None
        if paths:
            common = paths[0][0]
            for indices in zip(*paths):
                if len(set(indices)) != 1:
                    break
                common = indices[0]
            self.common_name = self.model[common][0]

    def __call__(self, world_offset=None):
        offset = glm.translate(glm.mat4(1), world_offset if world_offset is not None else glm.vec3(0))
        poses, deformation = [], {}
        for node, parent, local, inv_bind in self.virtual:
            pose = (poses[parent] if parent >= 0 else glm.mat4(1)) * local * node.tmp_transform
            poses.append(pose)
            if inv_bind is not None:
                deformation[node.name] = offset * pose * inv_bind
        if self.common_name and self.virtual[0][0].name in deformation:
            deformation.setdefault(self.common_name, deformation[self.virtual[0][0].name])
        poses, result = [], []
        for name, parent, local, inv_local, bind in self.model:
            parent_pose = poses[parent] if parent >= 0 else glm.mat4(1)
            pose = parent_pose * local
            desired = deformation.get(name)
            if desired is not None and inv_local is not None and abs(glm.determinant(parent_pose)) > 1e-10:
                pose = desired * bind
                t, r, s = decompose(inv_local * glm.inverse(parent_pose) * pose)
                result.append({'name': name, 'position': glm_vec3_to_json(t),
                               'rotation': glm_quat_to_json(glm.normalize(r)), 'scale': glm_vec3_to_json(s)})
            poses.append(pose)
        return result


def build_retarget_tree(root_json):
    """Build a role hierarchy for rigs whose joints are siblings in the source."""
    candidates = {}

    def collect(node, parent):
        local = calc_transform(pixel3d_json_to_glm_vec(node["position"]),
                               pixel3d_json_to_glm_quat(node["rotation"]),
                               pixel3d_json_to_glm_vec(node["scale"]))
        world = parent * local
        role = mixamo_role_from_name(node.get("name", ""))
        name = node.get("name", "").casefold()
        score = (2 if "twist" in name or "end" in name else 0) + (1 if "shoulder" in name else 0)
        if role and (role not in candidates or score < candidates[role][0]):
            candidates[role] = (score, node["name"], world)
        for child in node.get("child", []):
            collect(child, world)

    collect(root_json, glm.mat4(1.0))
    parents = {"Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1",
               "Neck": "Spine2", "Head": "Neck"}
    for side in ("Left", "Right"):
        parents.update({side + "Arm": "Spine2", side + "ForeArm": side + "Arm",
                        side + "Hand": side + "ForeArm", side + "UpLeg": "Hips",
                        side + "Leg": side + "UpLeg", side + "Foot": side + "Leg",
                        side + "ToeBase": side + "Foot"})
        for finger in ("Thumb1", "Index1", "Pinky1"):
            parents[side + "Hand" + finger] = side + "Hand"
    if "Hips" not in candidates:
        return None
    nodes = {}
    for role, (_, name, world) in candidates.items():
        parent = parents.get(role)
        while parent and parent not in candidates:
            parent = parents.get(parent)
        local = glm.inverse(candidates[parent][2]) * world if parent else world
        position, rotation, scale = decompose(local)
        nodes[role] = {"name": name, "position": glm_vec3_to_json(position),
                       "rotation": glm_quat_to_json(rotation), "scale": glm_vec3_to_json(scale), "child": []}
    for role, node in nodes.items():
        parent = parents.get(role)
        while parent and parent not in nodes:
            parent = parents.get(parent)
        if parent:
            nodes[parent]["child"].append(node)
    return nodes["Hips"]

def calc_hip_transform_1(mixamo_list, hips_gizmo, left_up_leg_gizmo, spine_gizmo):
    transform = hips_gizmo.calc_rotation_matrix(
        left_up_leg_gizmo.get_origin(), mixamo_list[Mixamo.LeftUpLeg])

    hip_gizmo_r = hips_gizmo.rotate(transform)

    roll = hip_gizmo_r.calc_roll(
        transform*spine_gizmo.get_origin(), mixamo_list[Mixamo.Spine])
    return transform * roll


def calc_hip_transform(mixamo_list, hips_node, left_up_leg_node, spine_node):
    hip_gizmo = hips_node.get_gizmo()
    left_up_leg_gizmo = left_up_leg_node.get_gizmo(hips_node.get_transform())
    spine_gizmo = spine_node.get_gizmo(hips_node.get_transform())
    origin = hip_gizmo.get_origin()
    hips = mixamo_list[Mixamo.Hips]
    target_left = mixamo_list[Mixamo.LeftUpLeg] - hips
    target_up = mixamo_list[Mixamo.Spine] - hips
    rest_left = hip_gizmo.get_local_pos(left_up_leg_gizmo.get_origin())
    rest_up = hip_gizmo.get_local_pos(spine_gizmo.get_origin())
    target_left = hip_gizmo.get_local_pos(origin + target_left)
    target_up = hip_gizmo.get_local_pos(origin + target_up)

    def frame(left, up):
        if glm.length(left) < 1e-7 or glm.length(up) < 1e-7:
            return None
        x = glm.normalize(left)
        y = up - x * glm.dot(x, up)
        if glm.length(y) < 1e-7:
            return None
        y = glm.normalize(y)
        return glm.mat3(x, y, glm.cross(x, y))

    source, target = frame(rest_left, rest_up), frame(target_left, target_up)
    if source is None or target is None:
        return glm.mat4(1.0)
    return glm.mat4(target * glm.transpose(source))
 

class ModelNode:
    def __init__(self, gizmo=Gizmo()):
        self.child = []
        self.gizmo = gizmo
        self.name = ""
        self.role_name = None
        self.position = glm.vec3(x=0.0, y=0.0, z=0.0)
        self.scale = glm.vec3(x=1.0, y=1.0, z=1.0)
        self.rotate = glm.quat(w=1.0, x=0.0, y=0.0, z=0.0)

        self.tmp_transform = glm.mat4(1.0)

    def find_node(self, name):
        if self.name == name:
            return [True, self]
        for child in self.child:
            is_find, node = child.find_node(name)
            if is_find:
                return [True, node]
        return [False, None]

    def set_pixel3d(self, pixel3d_node_json):
        self.name = pixel3d_node_json["name"]
        self.role_name = None
        self.position = pixel3d_json_to_glm_vec(pixel3d_node_json["position"])
        self.rotate = pixel3d_json_to_glm_quat(pixel3d_node_json["rotation"])
        self.scale = pixel3d_json_to_glm_vec(pixel3d_node_json["scale"])
        for child in pixel3d_node_json["child"]:
            new_node = ModelNode()
            new_node.set_pixel3d(child)
            self.child.append(new_node)

    def set_mixamo(self, pix3d_node_json, mixamo_idx_map, before_transform=None,
                   role_name=None, ancestor_roles=frozenset()):
        self.name = pix3d_node_json["name"]
        self.role_name = role_name or mixamo_role_from_name(self.name)
        self.position = pixel3d_json_to_glm_vec(
            pix3d_node_json["position"])
        self.rotate = pixel3d_json_to_glm_quat(pix3d_node_json["rotation"])
        self.scale = pixel3d_json_to_glm_vec(pix3d_node_json["scale"])
        if before_transform != None:
            self.position, self.rotate, self.scale = decompose(
                before_transform*self.get_transform())
        roles = set(ancestor_roles)
        roles.add(self.role_name)

        def visit_children(parent_json, inherited_transform=glm.mat4(1.0)):
            for child_json in parent_json.get("child", []):
                child_role = mixamo_role_from_name(child_json.get("name", ""))
                if child_role and child_role not in roles:
                    new_node = ModelNode()
                    new_node.set_mixamo(child_json, mixamo_idx_map,
                                        copy.deepcopy(inherited_transform),
                                        child_role, roles)
                    self.child.append(new_node)
                    continue

                # Fold helper/control nodes and duplicate role nodes into the
                # next deform bone's local transform instead of dropping them.
                local_transform = calc_transform(
                    pixel3d_json_to_glm_vec(child_json["position"]),
                    pixel3d_json_to_glm_quat(child_json["rotation"]),
                    pixel3d_json_to_glm_vec(child_json["scale"]))
                visit_children(child_json, inherited_transform * local_transform)

        visit_children(pix3d_node_json)

    def normalize_spine(self, parent_node=None, parent_transform=glm.mat4(1.0)):
        if self.role_name in (Mixamo.Spine.name, Mixamo.Spine1.name, Mixamo.Spine2.name,
                              Mixamo.LeftArm.name, Mixamo.RightArm.name, Mixamo.Neck.name):
            self.position.z = 0  # local_pos.z


        for child in self.child:
            child.normalize_spine(
                parent_node=self, parent_transform=self.tmp_transform*self.get_transform())

    def normalize(self, mixamo_list, mixamo_idx_map, len=0.0):
        if self.role_name == Mixamo.Hips.name:
            self.position = mixamo_list[mixamo_idx_map[self.role_name]]
        elif glm.length(self.position) > 1e-7:
            self.position = len * glm.normalize(self.position)

        for child in self.child:

            a = mixamo_list[mixamo_idx_map[self.role_name]]
            b = mixamo_list[mixamo_idx_map[child.role_name]]
            new_len = glm.distance(a, b)
            child.normalize(mixamo_list, mixamo_idx_map, new_len)

    def find_child(self, name):
        for child in self.child:
            if child.role_name == name:
                return child
        return None

    @staticmethod
    def _world_rotation(base, source, target, source_pole=None, target_pole=None, twist_limit=None):
        if min(glm.length(source), glm.length(target)) < 1e-7:
            return glm.mat4(1)
        swing = glm.quat_cast(glm.mat3(Gizmo._align(source, target)))
        rotation = swing
        axis = glm.normalize(target)
        if source_pole is not None and target_pole is not None:
            a = swing * source_pole
            a -= axis * glm.dot(a, axis)
            b = target_pole - axis * glm.dot(target_pole, axis)
            if min(glm.length(a), glm.length(b)) > 1e-6:
                a, b = glm.normalize(a), glm.normalize(b)
                angle = math.atan2(glm.dot(axis, glm.cross(a, b)), glm.dot(a, b))
                if twist_limit is not None:
                    # Elbow-plane estimates become unstable near a straight arm.
                    # Limit axial roll while preserving the solved limb direction.
                    angle = twist_limit * math.tanh(angle / twist_limit)
                twist = glm.quat_cast(glm.mat3(glm.rotate(glm.mat4(1), angle, axis)))
                rotation = glm.normalize(twist * swing)
        _, base_rotation, _ = decompose(base)
        local = glm.normalize(glm.inverse(base_rotation) * rotation * base_rotation)
        return glm.mat4(local)

    @staticmethod
    def _palm_frame(wrist, index, pinky):
        x = index - pinky
        if glm.length(x) < 1e-7:
            return None
        x = glm.normalize(x)
        y = (index + pinky) * .5 - wrist
        y -= x * glm.dot(x, y)
        if glm.length(y) < 1e-7:
            return None
        y = glm.normalize(y)
        return glm.mat3(x, y, glm.cross(x, y))

    def calc_animation(self, mixamo_list, mixamo_idx_map, parent_transform=glm.mat4(1.0),
                       world_mixamo_adjust=glm.vec3(0.0), arm_targets=None, hand_landmarks=None):
        if arm_targets is None:
            arm_targets = {}
        self.tmp_transform = glm.mat4(1.0)
        base = parent_transform * self.get_transform()
        role = self.role_name or ''
        side = 'Left' if role.startswith('Left') else 'Right' if role.startswith('Right') else None
        handled = False
        if role == Mixamo.Hips.name:
            self.tmp_transform = calc_hip_transform(mixamo_list, self,
                self.find_child(Mixamo.LeftUpLeg.name), self.find_child(Mixamo.Spine.name))
            handled = True
        elif side and role == side + 'Arm':
            fore = self.find_child(side + 'ForeArm')
            hand = fore.find_child(side + 'Hand') if fore else None
            ids = [mixamo_idx_map.get(side + part) for part in ('Arm', 'ForeArm', 'Hand')]
            if fore and hand and all(i is not None and mixamo_list[i] is not None for i in ids):
                shoulder, elbow, wrist = [mixamo_list[i] for i in ids]
                origin = glm.vec3(base[3])
                elbow_rest = glm.vec3((base * fore.get_transform())[3])
                wrist_rest = glm.vec3((base * fore.get_transform() * hand.get_transform())[3])
                upper, lower = elbow_rest-origin, wrist_rest-elbow_rest
                u, l = glm.length(upper), glm.length(lower)
                su, sl = glm.length(elbow-shoulder), glm.length(wrist-elbow)
                reach_vec = wrist-shoulder
                if min(u, l, su, sl, glm.length(reach_vec)) > 1e-6:
                    direction = glm.normalize(reach_vec)
                    pole = elbow-shoulder - direction * glm.dot(elbow-shoulder, direction)
                    rest_pole = glm.vec3(0, 0, -1)
                    if abs(glm.dot(glm.normalize(upper), rest_pole)) > .95:
                        rest_pole = glm.vec3(0, -1, 0)
                    if glm.length(pole) < .03 * (su+sl):
                        pole = rest_pole - direction * glm.dot(rest_pole, direction)
                        if glm.length(pole) < 1e-6:
                            pole = glm.cross(direction, glm.vec3(1, 0, 0))
                        if glm.length(pole) < 1e-6:
                            pole = glm.cross(direction, glm.vec3(0, 1, 0))
                    pole = glm.normalize(pole)
                    reach = min(u+l-1e-6, max(abs(u-l)+1e-6, glm.length(reach_vec)/(su+sl)*(u+l)))
                    along = (u*u-l*l+reach*reach)/(2*reach)
                    high = math.sqrt(max(0.0, u*u-along*along))
                    desired_upper = direction*along + pole*high
                    desired_lower = direction*reach-desired_upper
                    self.tmp_transform = self._world_rotation(base, upper, desired_upper, rest_pole, pole,
                                                             math.radians(60))
                    arm_targets[side + 'ForeArm'] = desired_lower
                    handled = True
        elif side and role == side + 'ForeArm' and role in arm_targets:
            hand = self.find_child(side + 'Hand')
            if hand:
                rest = glm.vec3((base * hand.get_transform())[3])-glm.vec3(base[3])
                self.tmp_transform = self._world_rotation(base, rest, arm_targets[role])
                handled = True
        elif side and role == side + 'Hand':
            points = (hand_landmarks or {}).get(side)
            index = self.find_child(side + 'HandIndex1')
            pinky = self.find_child(side + 'HandPinky1')
            if points and index and pinky:
                wrist = glm.vec3(base[3])
                source = self._palm_frame(wrist, glm.vec3((base*index.get_transform())[3]),
                                          glm.vec3((base*pinky.get_transform())[3]))
                target = self._palm_frame(points[0], points[5], points[17])
                if source is not None and target is not None:
                    _, q, _ = decompose(base)
                    world = glm.quat_cast(target * glm.transpose(source))
                    local = glm.normalize(glm.inverse(q)*world*q)
                    self.tmp_transform = glm.mat4(limit_rotation(local, 65))
            # A single noisy thumb point cannot determine wrist twist.
            handled = True

        if not handled and len(self.child) > 0:
            current_gizmo = self.get_gizmo(parent_transform)
            target_node = self.child[0]
            target_gizmo = target_node.get_gizmo(base)
            target_vec = world_mixamo_adjust + mixamo_list[mixamo_idx_map[target_node.role_name]]
            self.tmp_transform = current_gizmo.calc_rotation_matrix(target_gizmo.get_origin(), target_vec)

        for child in self.child:
            child_base = base*self.tmp_transform
            child_origin = child.get_gizmo(child_base).get_origin()
            child_target = mixamo_list[mixamo_idx_map[child.role_name]]
            adjustment = child_origin-child_target if child_target is not None else world_mixamo_adjust
            child.calc_animation(mixamo_list, mixamo_idx_map, child_base,
                                 world_mixamo_adjust=adjustment,
                                 arm_targets=arm_targets, hand_landmarks=hand_landmarks)

    def get_transform(self):
        return calc_transform(self.position, self.rotate, self.scale)

    def get_gizmo(self, parent_transform=glm.mat4(1.0), is_apply_transform=True):
        if is_apply_transform:
            return self.gizmo.rotate(parent_transform*self.get_transform())
        else:
            return self.gizmo.rotate(parent_transform)

    def get_gizmo_apply_tmp(self, parent_transform=glm.mat4(1.0)):
        return self.gizmo.rotate(parent_transform*self.get_transform()*self.tmp_transform)

    def get_vec_and_group_list(self, result_vec_list, result_group_list, parent_transform=glm.mat4(1.0),  group_list=None, is_apply_tmp_transform=False):
        if is_apply_tmp_transform:
            result_vec_list.append(self.get_gizmo_apply_tmp(
                parent_transform).get_origin())
        else:
            result_vec_list.append(self.get_gizmo(
                parent_transform).get_origin())
        if group_list == None:
            group_list = []
        group_list.append(len(result_vec_list) - 1)

        if len(self.child) == 0:
            result_group_list.append(copy.deepcopy(group_list))
            group_list.clear()
            return

        for child in self.child:
            if is_apply_tmp_transform:
                child.get_vec_and_group_list(
                    result_vec_list, result_group_list, group_list=group_list, parent_transform=copy.deepcopy(parent_transform*self.get_transform() * self.tmp_transform), is_apply_tmp_transform=is_apply_tmp_transform)
            else:
                child.get_vec_and_group_list(
                    result_vec_list, result_group_list, group_list=group_list, parent_transform=copy.deepcopy(parent_transform*self.get_transform()), is_apply_tmp_transform=is_apply_tmp_transform)

    def tmp_to_json(self, bones_json, visibility_list, mixamo_idx_map, min_visibility=0.6):
        [t, r, s] = decompose(self.tmp_transform)
        visibility = visibility_list[mixamo_idx_map[self.role_name]]
        # Include identity rotations so an observed return to the bind pose
        # does not get interpolated across an omitted keyframe.
        if visibility is not None and visibility >= min_visibility:
            bone_json = {
                "name": self.name,
                "rotation": glm_quat_to_json(r),
                "position": glm_vec3_to_json(t),
                "scale": glm_vec3_to_json(s)
            }
            bones_json["bones"].append(bone_json)
        for child in self.child:
            child.tmp_to_json(bones_json, visibility_list,
                              mixamo_idx_map, min_visibility)
