"""Two-link analytic IK with conservative elbow/knee flexion limits."""
import math
import glm
from helper.mixamo import Mixamo


def constrain_chain(points, root_index, middle_index, end_index, max_flex_degrees):
    root, middle, end = (points[i] for i in (root_index, middle_index, end_index))
    if any(p is None for p in (root, middle, end)):
        return
    upper, lower = glm.length(middle - root), glm.length(end - middle)
    distance = glm.length(end - root)
    if min(upper, lower, distance) < 1e-6:
        return
    direction = (end - root) / distance
    pole = middle - root - direction * glm.dot(middle - root, direction)
    if glm.length(pole) < 1e-6:
        return  # A straight limb has no reliable bend plane.
    pole = glm.normalize(pole)
    # Flexion is zero for a straight limb.
    minimum = math.sqrt(max(0.0, upper**2 + lower**2 +
                            2 * upper * lower * math.cos(math.radians(max_flex_degrees))))
    reach = min(upper + lower - 1e-7, max(minimum, distance))
    along = (upper**2 - lower**2 + reach**2) / (2 * reach)
    height = math.sqrt(max(0.0, upper**2 - along**2))
    points[middle_index] = root + direction * along + pole * height
    points[end_index] = root + direction * reach


def constrain_body(points):
    for side in ('Left', 'Right'):
        for chain, limit in [(('Arm', 'ForeArm', 'Hand'), 155),
                             (('UpLeg', 'Leg', 'Foot'), 150)]:
            indices = [int(Mixamo[side + joint]) for joint in chain]
            constrain_chain(points, *indices, limit)
    return points
