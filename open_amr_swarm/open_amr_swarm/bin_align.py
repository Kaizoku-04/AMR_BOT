"""Where is the robot along the aisle, measured on the rack itself (pure logic, numpy only — unit-tested).

A bin transfer needs the robot within about 15 mm of the bin. Its map pose can't give that: in 30 recorded transfers the
robots stood 8-232 mm off, all but one short (openamr-swarm notes, 2026-12-22): AMCL ran ahead along the aisle and the
arrival tolerance is 80 mm. The rack's uprights can: they stand `proud` metres out of the recessed bay face on both sides of
the aisle, one at every bin boundary, at the height of the safety scanner.

measure() fits a scan to that profile: post faces at half an aisle width from the axis, recessed faces `proud` behind, posts
half a bin pitch before and after the bin. Free: the offset along the aisle, the offset across, the heading and the aisle's
half width (so no site dimension has to match to the millimetre). Returns None rather than a doubtful number.
"""
import math

import numpy as np


class Rack:
    def __init__(self, pitch=1.5, post=0.10, proud=0.10, half_width=0.9):
        self.pitch, self.post, self.proud, self.half_width = pitch, post, proud, half_width


def _residuals(p, pts, r):
    """Signed distances of the points to the nearest rack surface and their jacobian, for p = (e, l, yaw, half width).
    A base-frame point q lies at R(yaw) q + (-e, l) in the bin's frame (x along the aisle, the bin at 0)."""
    e, l, a, w = p
    c, s = math.cos(a), math.sin(a)
    X, Y = c * pts[:, 0] - s * pts[:, 1] - e, s * pts[:, 0] + c * pts[:, 1] + l
    dXa, dYa = -s * pts[:, 0] - c * pts[:, 1], c * pts[:, 0] - s * pts[:, 1]
    side = np.where(Y >= 0, 1.0, -1.0)
    depth = side * Y - w                                   # 0 = post face, proud = recessed face
    u = X - r.pitch * np.round(X / r.pitch - 0.5) - r.pitch / 2      # along, from the nearest post's centre
    h = r.post / 2
    on_post = np.abs(u) <= h
    # candidate surfaces: the face of a post, the recessed face, the flank of a post (between both depths)
    d_face = np.where(on_post, depth, np.hypot(depth, np.abs(u) - h))
    d_back = np.where(on_post, np.inf, depth - r.proud)
    flank = np.abs(u) - h
    d_flank = np.where((depth > 0) & (depth < r.proud), flank, np.inf)
    which = np.argmin(np.abs(np.stack([d_face, d_back, d_flank])), axis=0)
    res = np.choose(which, [np.where(on_post, depth, d_face), np.where(np.isfinite(d_back), d_back, 9.0),
                            np.where(np.isfinite(d_flank), d_flank, 9.0)])
    J = np.zeros((len(pts), 4))
    flat = (which == 1) | ((which == 0) & on_post)
    J[flat, 1], J[flat, 2], J[flat, 3] = side[flat], (side * dYa)[flat], -1.0
    f = which == 2
    su = np.sign(u)
    J[f, 0], J[f, 2] = -su[f], (su * dXa)[f]
    corner = (which == 0) & ~on_post                       # off the corner of a post: along the line to that corner
    n = np.maximum(np.abs(res), 1e-6)
    gx, gd = su * (np.abs(u) - h) / n, depth / n
    J[corner, 0], J[corner, 1] = -gx[corner], (gd * side)[corner]
    J[corner, 2], J[corner, 3] = (gx * dXa + gd * side * dYa)[corner], -gd[corner]
    return res, J, u, which


def _fit(p, pts, r, n=12, scale=0.02):
    p = np.array(p, float)
    prior = np.diag([0.0, 1e-3, 1e-3, 1e-3])
    p0 = p.copy()
    for _ in range(n):
        res, J, _, _ = _residuals(p, pts, r)
        wt = 1.0 / (1.0 + (res / scale) ** 2) ** 2           # Geman-McClure: a pallet, a person or a carton is ignored
        A = J.T @ (J * wt[:, None]) + prior + 1e-9 * np.eye(4)
        step = np.linalg.solve(A, -(J.T @ (wt * res)) - prior @ (p - p0))
        p += np.clip(step, -0.05, 0.05)
        if np.abs(step).max() < 1e-5:
            break
    res, _, u, which = _residuals(p, pts, r)
    return p, res, u, which


def measure(points, rack=None, search_m=0.35, reach=1.25, max_rms=0.02, min_ratio=1.15):
    """points: (N, 2) scan points in the robot's base frame, robot heading along the aisle. Returns dict(ahead = metres the
    bin's centre lies in front of the robot (negative: behind), left, yaw, half_width, rms, posts) or None."""
    r = rack or Rack()
    pts = np.asarray(points, float).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(1)]
    keep = (np.abs(pts[:, 0]) < reach) & (np.abs(pts[:, 1]) > 0.45) & (np.abs(pts[:, 1]) < r.half_width + r.proud + 0.35)
    pts = pts[keep]
    if len(pts) < 60 or (pts[:, 1] > 0).sum() < 20 or (pts[:, 1] < 0).sum() < 20:
        return None                                         # needs both sides: offset, heading and width all hang on it
    fits = []
    for e in np.arange(-search_m, search_m + 1e-9, 0.05):
        p, res, u, which = _fit((e, 0.0, 0.0, r.half_width), pts, r, n=8)
        cost = np.minimum(np.abs(res), 0.05).mean()
        fits.append((cost, p, res, u, which))
    fits.sort(key=lambda f: f[0])
    cost, p = fits[0][:2]
    # things standing flush with the posts can look like posts: another offset that fits almost as well means no answer
    # (60 random scans: clean racks 1.29 or more; every wrong answer 1.10 or less)
    if any(f[0] < min_ratio * cost for f in fits if abs(f[1][0] - p[0]) > 0.04):
        return None
    p, res, u, which = _fit(p, pts, r)
    ok = np.abs(res) < 0.03
    # the offset along the aisle is seen only on the posts' flanks and edges: count the posts with points on them
    X = pts[:, 0] - p[0]
    side = np.sign(pts[:, 1])
    posts = set()
    for sg in (-1, 1):
        for k in (-1, 1):
            near = ok & (side == sg) & (np.abs(X - k * r.pitch / 2) < r.post / 2 + 0.03) & (which != 1)
            if near.sum() >= 4:
                posts.add((sg, k))
    rms = float(np.sqrt((res[ok] ** 2).mean())) if ok.any() else 9.0
    if ok.mean() < 0.6 or rms > max_rms or len(posts) < 2 or abs(p[0]) > search_m or abs(p[2]) > 0.2:
        return None
    # offsets are at the robot's own axis: `ahead` along the robot's heading for a straight move of that length
    return dict(ahead=float(p[0]), left=float(p[1]), yaw=float(p[2]), half_width=float(p[3]), rms=rms, posts=len(posts))


def scan_points(ranges, angle_min, angle_inc, mount, r_min=0.05, r_max=3.0):
    """LaserScan arrays -> base-frame points; mount = (x, y, yaw) of the scanner on the base."""
    d = np.asarray(ranges, float)
    a = angle_min + angle_inc * np.arange(len(d)) + mount[2]
    ok = np.isfinite(d) & (d > r_min) & (d < r_max)
    return np.stack([mount[0] + d[ok] * np.cos(a[ok]), mount[1] + d[ok] * np.sin(a[ok])], axis=1)
