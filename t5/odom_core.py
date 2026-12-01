import math

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class _NN:

    def __init__(self, pts):
        self.pts = pts
        self.tree = cKDTree(pts) if cKDTree is not None else None

    def query(self, q):
        if self.tree is not None:
            d, i = self.tree.query(q)
            return d, i
        d2 = ((q[:, None, :] - self.pts[None, :, :]) ** 2).sum(-1)
        i = np.argmin(d2, axis=1)
        return np.sqrt(d2[np.arange(len(q)), i]), i


class OdomCore:
    def __init__(self, lidar_xyz=(0.22, 0.0, 0.11), min_range=0.15, max_range=10.0,
                 floor_z=-0.18, kf_dist=0.3, kf_yaw=0.25, icp_iters=12, yaw_prior=1e4,
                 trans_prior=5.0, cmd_gain=0.9):
        self.lidar = np.array(lidar_xyz, float)
        self.min_range, self.max_range = min_range, max_range
        self.floor_z = floor_z
        self.kf_dist, self.kf_yaw = kf_dist, kf_yaw
        self.iters = icp_iters
        self.yaw_prior = yaw_prior
        self.trans_prior = trans_prior
        self.cmd_gain = cmd_gain
        self.cmd = None
        self.t_cmd = None
        self.R_imu = None
        self.yaw0 = None
        self.gyro_yaw = 0.0
        self.t_gyro = None
        self.have_orient = False
        self.x = np.zeros(2)
        self.yaw = 0.0
        self.v = np.zeros(2)
        self.w = 0.0
        self.t_pose = None
        self.kf = None
        self.stats = dict(scans=0, icp_ok=0, icp_bad=0, kf=0)

    def on_imu(self, q_xyzw, gyro_z, t):
        x, y, z, w = q_xyzw
        n = math.sqrt(x * x + y * y + z * z + w * w)
        if n > 0.5 and all(math.isfinite(v) for v in q_xyzw):
            self.R_imu = quat_to_rot(x, y, z, w)
            self.have_orient = True
            if self.yaw0 is None:
                self.yaw0 = yaw_of(self.R_imu)
        if math.isfinite(gyro_z):
            if self.t_gyro is not None and 0 < t - self.t_gyro < 0.5:
                self.gyro_yaw = wrap(self.gyro_yaw + gyro_z * (t - self.t_gyro))
            self.t_gyro = t
            self.w = gyro_z

    def on_cmd(self, vx, vy, t):
        if math.isfinite(vx) and math.isfinite(vy):
            self.cmd = np.array([vx, vy]) * self.cmd_gain
            self.t_cmd = t

    def pred_velocity(self, t):
        if self.cmd is not None and self.t_cmd is not None and 0 <= t - self.t_cmd < 0.5:
            yi = self.imu_yaw()
            yaw = yi if yi is not None else self.yaw
            c, s = math.cos(yaw), math.sin(yaw)
            return np.array([c * self.cmd[0] - s * self.cmd[1], s * self.cmd[0] + c * self.cmd[1]])
        return self.v

    def imu_yaw(self):
        if self.have_orient:
            return wrap(yaw_of(self.R_imu) - self.yaw0)
        if self.t_gyro is not None:
            return self.gyro_yaw
        return None

    def tilt(self):
        if not self.have_orient:
            return np.eye(3)
        return rz(-yaw_of(self.R_imu)) @ self.R_imu

    def orientation(self):
        return rz(self.yaw) @ self.tilt()

    def scan_points(self, ranges, angle_min, angle_inc):
        r = np.asarray(ranges, float)
        a = angle_min + angle_inc * np.arange(len(r))
        ok = np.isfinite(r) & (r > self.min_range) & (r < self.max_range)
        r, a = r[ok], a[ok]
        p = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], 1) + self.lidar
        body = (p[:, 0] > -0.45) & (p[:, 0] < 0.5) & (np.abs(p[:, 1]) < 0.3)
        p = p @ self.tilt().T
        keep = (p[:, 2] > self.floor_z) & ~body
        return p[keep, :2], a[keep]

    @staticmethod
    def normals(pts):
        n = np.zeros_like(pts)
        good = np.zeros(len(pts), bool)
        k = 2
        for i in range(len(pts)):
            lo, hi = max(0, i - k), min(len(pts), i + k + 1)
            nb = pts[lo:hi]
            nb = nb[np.linalg.norm(nb - pts[i], axis=1) < 0.15]
            if len(nb) < 3:
                continue
            c = nb - nb.mean(0)
            w, v = np.linalg.eigh(c.T @ c)
            if w[0] > 0.2 * w[1]:
                continue
            n[i] = v[:, 0]
            good[i] = True
        return n, good

    def _set_kf(self, local):
        R2 = rz(self.yaw)[:2, :2]
        world = local @ R2.T + self.x
        n, good = self.normals(world)
        if good.sum() < 30:
            return
        self.kf = dict(pts=world[good], n=n[good], nn=_NN(world[good]),
                       x=self.x.copy(), yaw=self.yaw)
        self.stats["kf"] += 1

    def icp(self, local, x0, yaw0, yaw_meas):
        x, yaw = x0.copy(), yaw0
        kf = self.kf
        sub = local[:: max(1, len(local) // 400)]
        thr_seq = np.linspace(0.4, 0.08, self.iters)
        inl = 0
        for it in range(self.iters):
            c, s = math.cos(yaw), math.sin(yaw)
            w = sub @ np.array([[c, s], [-s, c]]) + x
            d, idx = kf["nn"].query(w)
            m = d < thr_seq[it]
            inl = int(m.sum())
            if inl < 25:
                return x0, yaw0, False, 0.0
            p, q, n = w[m], kf["pts"][idx[m]], kf["n"][idx[m]]
            r = np.einsum("ij,ij->i", n, p - q)
            perp = np.stack([-(p[:, 1] - x[1]), p[:, 0] - x[0]], 1)
            J = np.stack([n[:, 0], n[:, 1], np.einsum("ij,ij->i", n, perp)], 1)
            hub = 0.03
            wgt = np.where(np.abs(r) < hub, 1.0, hub / np.abs(r))
            H = (J * wgt[:, None]).T @ J
            g = -(J * wgt[:, None]).T @ r
            if self.trans_prior > 0:
                H[0, 0] += self.trans_prior
                H[1, 1] += self.trans_prior
                g[:2] += -self.trans_prior * (x - x0)
            if yaw_meas is not None:
                H[2, 2] += self.yaw_prior
                g[2] += -self.yaw_prior * wrap(yaw - yaw_meas)
            H += np.diag([1e-3, 1e-3, 1e-3])
            dx = np.linalg.solve(H, g)
            x = x + dx[:2]
            yaw = wrap(yaw + dx[2])
            if np.abs(dx[:2]).max() < 1e-4 and abs(dx[2]) < 1e-5:
                break
        frac = inl / max(1, len(sub))
        rms = float(np.sqrt(np.mean(np.minimum(r ** 2, 0.05 ** 2)))) if inl else 1.0
        return x, yaw, (frac > 0.35 and rms < 0.04), frac

    def on_scan(self, ranges, angle_min, angle_inc, t):
        self.stats["scans"] += 1
        yaw_meas = self.imu_yaw()
        local, _ = self.scan_points(ranges, angle_min, angle_inc)
        dt = 0.0 if self.t_pose is None else max(0.0, min(0.2, t - self.t_pose))
        x_pred = self.x + self.pred_velocity(t) * dt
        yaw_pred = yaw_meas if yaw_meas is not None else self.yaw
        if self.kf is None or len(local) < 30:
            self.yaw = yaw_pred
            if self.kf is None and len(local) >= 30:
                self._set_kf(local)
            self.t_pose = t
            return
        x, yaw, ok, _ = self.icp(local, x_pred, yaw_pred, yaw_meas)
        if ok:
            self.stats["icp_ok"] += 1
            if dt > 0:
                v_new = (x - self.x) / dt
                self.v = 0.5 * self.v + 0.5 * v_new
            self.x, self.yaw = x, yaw
        else:
            self.stats["icp_bad"] += 1
            self.x, self.yaw = x_pred, yaw_pred
            self.v *= 0.5
        self.t_pose = t
        if (not ok or np.linalg.norm(self.x - self.kf["x"]) > self.kf_dist
                or abs(wrap(self.yaw - self.kf["yaw"])) > self.kf_yaw):
            self._set_kf(local)

    def pose_at(self, t):
        dt = 0.0 if self.t_pose is None else max(0.0, min(0.25, t - self.t_pose))
        xy = self.x + self.pred_velocity(t) * dt
        yaw_meas = self.imu_yaw()
        yaw = yaw_meas if yaw_meas is not None else self.yaw
        R = rz(yaw) @ self.tilt()
        c, s = math.cos(yaw), math.sin(yaw)
        vb = np.array([c * self.v[0] + s * self.v[1], -s * self.v[0] + c * self.v[1]])
        return np.array([xy[0], xy[1], 0.0]), rot_to_quat(R), vb, self.w
