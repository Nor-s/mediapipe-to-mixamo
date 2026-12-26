import glm
import math

class Gizmo:
    def __init__(self, r=glm.vec3(0.0, 0.0, 0.0),
                 x=glm.vec3(1.0, 0.0, 0.0),
                 y=glm.vec3(0.0, 1.0, 0.0),
                 z=glm.vec3(0.0, 0.0, 1.0)):
        self.r = r
        self.x = x
        self.y = y
        self.z = z

    def set_origin(self, r=glm.vec3(0.0, 0.0, 0.0)):
        self.r = r

    def rotate(self, transform_mat):
        r = transform_mat * self.r
        # Basis vectors are directions. Multiplying mat4 by vec3 adds the
        # translation in PyGLM, corrupting the joint coordinate system.
        basis = glm.mat3(transform_mat)
        x = basis * self.x
        y = basis * self.y
        z = basis * self.z
        return Gizmo(r, x, y, z)

    def calc_rotation_matrix(self, world_start, world_end):
        return self._align(self.get_local_pos(world_start), self.get_local_pos(world_end))

    @staticmethod
    def _align(start, end):
        if glm.length(start) < 1e-7 or glm.length(end) < 1e-7:
            return glm.mat4(1.0)
        a, b = glm.normalize(start), glm.normalize(end)
        dot = max(-1.0, min(1.0, float(glm.dot(a, b))))
        axis = glm.cross(a, b)
        if glm.length(axis) < 1e-7:
            if dot >= 0:
                return glm.mat4(1.0)
            helper = glm.vec3(1, 0, 0) if abs(a.x) < 0.9 else glm.vec3(0, 1, 0)
            axis = glm.cross(a, helper)
        return glm.rotate(glm.mat4(1.0), math.acos(dot), glm.normalize(axis))

    def calc_roll(self, world_start, world_end):
        a = self.get_local_pos(world_start)
        b = self.get_local_pos(world_end)
        a.x = b.x = 0
        if glm.length(a) < 1e-7 or glm.length(b) < 1e-7:
            return glm.mat4(1.0)
        a, b = glm.normalize(a), glm.normalize(b)
        angle = math.atan2(glm.cross(a, b).x, glm.dot(a, b))
        return glm.rotate(glm.mat4(1.0), angle, glm.vec3(1, 0, 0))

    # def calc_roll(self, world_start, world_end):

    def get_origin(self):
        return self.r

    def get_local_pos(self, world_pos):
        b = world_pos - self.r
        A = glm.mat3(self.x, self.y, self.z)
        if abs(glm.determinant(A)) < 1e-10:
            return glm.vec3(0.0)
        return glm.inverse(A) * b
