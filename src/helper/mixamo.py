from enum import auto, IntEnum
import re



class Mixamo(IntEnum):
    Hips = 0
    Spine = auto()
    Spine1 = auto()
    Spine2 = auto()
    Neck = auto()
    Head = auto()
    LeftArm = auto()
    LeftForeArm = auto()
    LeftHand = auto()
    LeftHandThumb1 = auto()
    LeftHandIndex1 = auto()
    LeftHandPinky1 = auto()
    RightArm = auto()
    RightForeArm = auto()
    RightHand = auto()
    RightHandThumb1 = auto()
    RightHandIndex1 = auto()
    RightHandPinky1 = auto()
    LeftUpLeg = auto()
    LeftLeg = auto()
    LeftFoot = auto()
    LeftToeBase = auto()
    RightUpLeg = auto()
    RightLeg = auto()
    RightFoot = auto()
    RightToeBase = auto()


_CANONICAL_BONES = {
    re.sub(r"[^a-z0-9]", "", name.casefold()): name
    for name in (
        "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumb1",
        "LeftHandIndex1", "LeftHandPinky1", "RightArm", "RightForeArm",
        "RightHand", "RightHandThumb1", "RightHandIndex1", "RightHandPinky1",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    )
}


def mixamo_role_from_name(name):
    """Map common Mixamo, Blender and prefixed game-rig names to a Mixamo role."""
    if not isinstance(name, str) or not name.strip():
        return None
    source = name.rsplit(":", 1)[-1].casefold().replace("mixamorig", "")
    compact = re.sub(r"[^a-z0-9]", "", source)
    if compact in _CANONICAL_BONES:
        return _CANONICAL_BONES[compact]

    tokens = [token for token in re.split(r"[^a-z0-9]+", source) if token]
    if not tokens:
        return None
    side = None
    if "left" in tokens or "l" in tokens or source.endswith(".l") or source.endswith("_l"):
        side = "Left"
    elif "right" in tokens or "r" in tokens or source.endswith(".r") or source.endswith("_r"):
        side = "Right"

    if any("hip" == token or "pelvis" == token for token in tokens):
        return "Hips"
    if "neck" in tokens:
        return "Neck"
    if "head" in tokens:
        return "Head"

    if "spine" in tokens:
        match = re.search(r"spine[_ ]?0*(\d+)", source)
        number = int(match.group(1)) if match else 0
        # Many non-Mixamo rigs number their first spine joint as spine_01.
        if "_" in source and number == 1:
            return "Spine"
        if number <= 1:
            return "Spine"
        if number == 2:
            return "Spine1"
        return "Spine2"
    if any(token in {"chest", "upperchest", "torso"} for token in tokens):
        return "Spine2"

    if side is None:
        return None
    compact_tokens = "_".join(tokens)
    if any(token in tokens for token in ("thumb", "index", "pinky")):
        finger = next(token for token in ("thumb", "index", "pinky") if token in tokens)
        return f"{side}Hand{finger.title()}1"
    if "hand" in tokens or "wrist" in tokens:
        return f"{side}Hand"
    if any(token in tokens for token in ("forearm", "lowerarm", "elbow")):
        return f"{side}ForeArm"
    if any(token in tokens for token in ("upperarm", "arm", "shoulder")):
        return f"{side}Arm"
    if any(token in tokens for token in ("toe", "toes", "ball")) or "footend" in compact_tokens:
        return f"{side}ToeBase"
    if any(token in tokens for token in ("foot", "ankle")):
        return f"{side}Foot"
    if any(token in tokens for token in ("shin", "calf", "lowerleg", "leg")):
        return f"{side}Leg"
    if any(token in tokens for token in ("thigh", "upperleg", "upleg")):
        return f"{side}UpLeg"
    return None
