"""
Forward kinematics and small Cartesian moves for the ARC arm.
Carried over from ARC_Grok (it was correct and well tested on the arm),
with the geometry and joint conventions unchanged.

World frame (mm):
  origin = base rotation axis at the wooden base top
  X = forward (base 0)
  Y = left (positive base)
  Z = up
"""

import math

import numpy as np

IK_JOINTS = ["base", "shoulder", "elbow", "wrist_pitch", "wrist_roll"]


def _rad(deg):
    return math.radians(deg)


class Kinematics:
    def __init__(self, config):
        k = config["kinematics"]
        self.shoulder_height = k["base_plate_height"] + k["shoulder_axis_above_plate"]
        self.L1 = k["upper_arm"]
        self.L2 = k["forearm"]
        self.d_wp = k["wrist_pitch_offset"]
        self.L3 = k["tool_length"]
        self.d_g = k["tool_offset"]
        self.grip_back = k["grip_centre_behind_tip"]
        # z_min moved under config["safety"] in ARC_Muse; fall back to the
        # ARC_Grok location so an old config still loads.
        safety = config.get("safety", {})
        self.z_min = safety.get("z_min", config.get("safety", {}).get("z_min"))
        self.limits = {
            name: (cfg["min_angle"], cfg["max_angle"])
            for name, cfg in config["joints"].items()
            if name in IK_JOINTS
        }

    def forward(self, angles, point="grip"):
        """Return grip or tip position as np.array([x, y, z]) in mm."""
        b = _rad(angles.get("base", 0))
        s = _rad(angles.get("shoulder", 0))
        e = _rad(angles.get("elbow", 0))
        wp = _rad(angles.get("wrist_pitch", 0))
        wr = _rad(angles.get("wrist_roll", 0))

        ux, uz = math.sin(s), math.cos(s)
        elbow = np.array([
            self.L1 * ux,
            0.0,
            self.shoulder_height + self.L1 * uz,
        ])

        phi_f = s + math.pi / 2 - e
        fx, fz = math.sin(phi_f), math.cos(phi_f)
        ax, az = math.sin(phi_f - math.pi / 2), math.cos(phi_f - math.pi / 2)
        wrist = (
            elbow
            + self.L2 * np.array([fx, 0.0, fz])
            + self.d_wp * np.array([ax, 0.0, az])
        )

        phi_t = phi_f - wp
        tx, tz = math.sin(phi_t), math.cos(phi_t)
        tax, taz = math.sin(phi_t - math.pi / 2), math.cos(phi_t - math.pi / 2)
        tool = np.array([tx, 0.0, tz])
        above = np.array([tax, 0.0, taz])
        side = np.cross(tool, above)
        above_rolled = above * math.cos(wr) + side * math.sin(wr)

        along = self.L3 if point == "tip" else (self.L3 - self.grip_back)
        pos = wrist + along * tool + self.d_g * above_rolled

        c, sb = math.cos(b), math.sin(b)
        x, y, z = pos
        return np.array([x * c - y * sb, x * sb + y * c, z])

    def jacobian(self, angles, point="grip", h=0.5):
        p0 = self.forward(angles, point)
        J = np.zeros((3, len(IK_JOINTS)))
        for i, name in enumerate(IK_JOINTS):
            bumped = dict(angles)
            bumped[name] = bumped.get(name, 0.0) + h
            J[:, i] = (self.forward(bumped, point) - p0) / h
        return J

    def cartesian_step(self, angles, dx, dy, dz, point="grip", iterations=15):
        """
        Solve a small Cartesian move.
        Returns (new_angles, reached_xyz, target_xyz, error_mm, clamped).

        NOTE: the solver clamps joint angles to their limits while it
        iterates (as ARC_Grok's did). That is solver-internal only - the
        result still passes through Joint's raising safe-limit check
        before anything moves.
        """
        q = {name: float(angles.get(name, 0.0)) for name in IK_JOINTS}
        start = self.forward(q, point)
        target = start + np.array([dx, dy, dz], dtype=float)
        clamped = False
        if self.z_min is not None and target[2] < self.z_min:
            target[2] = float(self.z_min)
            clamped = True
        lam = 2.0

        for _ in range(iterations):
            p = self.forward(q, point)
            err = target - p
            if np.linalg.norm(err) < 0.4:
                break
            J = self.jacobian(q, point)
            JJt = J @ J.T + lam * np.eye(3)
            try:
                dq = J.T @ np.linalg.solve(JJt, err)
            except np.linalg.LinAlgError:
                break
            for i, name in enumerate(IK_JOINTS):
                q[name] += float(dq[i])
                lo, hi = self.limits[name]
                q[name] = max(lo, min(hi, q[name]))

        reached = self.forward(q, point)
        error = float(np.linalg.norm(target - reached))
        return q, reached, target, error, clamped

    def format_xyz(self, angles):
        grip = self.forward(angles, "grip")
        tip = self.forward(angles, "tip")
        return (
            f"grip  x={grip[0]:7.1f}  y={grip[1]:7.1f}  z={grip[2]:7.1f} mm\n"
            f"tip   x={tip[0]:7.1f}  y={tip[1]:7.1f}  z={tip[2]:7.1f} mm"
        )
