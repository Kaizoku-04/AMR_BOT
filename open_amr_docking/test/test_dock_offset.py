"""Per-robot dock calibration (ADR-051): a scanner that reads long by d (sim/ros/scan_noise.py, nanoScan3 datasheet
+-10 mm, constant per robot) puts the detected V apex d too far away; `dock_offset_m` = d must cancel that.

c75_real (2026-12-12): amr_2's front scanner read -8.7 mm, the robot docked 14-15.3 mm off while believing 5-6 mm."""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from open_amr_docking.bay_marker_detector import BayMarkerDetector  # noqa: E402
from open_amr_docking.v_marker import apply_dock_offset, detect, template_scan  # noqa: E402

W, D = 0.30, 0.06
STEP, AMIN, AMAX = math.radians(0.5), -1.13, 1.13


def biased_points(true, bias):
    """The scan of the marker with `bias` metres added to every range (a constant scanner offset)."""
    pts = template_scan(true, W, D, angle_min=AMIN, angle_max=AMAX, step=STEP)
    r = np.hypot(pts[:, 0], pts[:, 1])
    return pts * ((r + bias) / r)[:, None]


@pytest.mark.parametrize('dist,lat,yaw_deg', [(1.3, 0.0, 0.0), (0.9, 0.03, 4.0), (0.45, 0.0, 0.0)])
@pytest.mark.parametrize('bias', [0.010, -0.0087, 0.0153])
def test_offset_equal_to_the_bias_cancels_the_error(dist, lat, yaw_deg, bias):
    true = (dist, lat, math.radians(yaw_deg))
    pose, info = detect(biased_points(true, bias), (true[0] + 0.05, true[1], true[2]), W, D)
    assert pose is not None, info
    # along the marker axis the detected apex is `bias` too far (the marker looks farther away when ranges read long)
    ax = (math.cos(true[2]), math.sin(true[2]))
    along = (pose[0] - true[0]) * ax[0] + (pose[1] - true[1]) * ax[1]
    assert abs(along - bias) < 0.0015, (along, bias)
    fixed = apply_dock_offset(pose, bias)
    assert math.hypot(fixed[0] - true[0], fixed[1] - true[1]) < 0.001      # < 1 mm after the calibration
    assert abs(fixed[2] - pose[2]) < 1e-12                                   # the heading is untouched


def test_offset_zero_is_the_identity_and_sign_is_back_toward_the_robot():
    assert apply_dock_offset((1.0, 2.0, 0.3), 0.0) == (1.0, 2.0, 0.3)
    x, y, yaw = apply_dock_offset((5.0, 0.0, 0.0), 0.010)       # marker axis +x: pulled 10 mm toward the robot (-x)
    assert (round(x, 6), round(y, 6)) == (4.99, 0.0)
    x, y, _ = apply_dock_offset((-5.0, 1.0, math.pi), 0.010)    # marker axis -x (the receiving bay): +10 mm in x
    assert (round(x, 6), round(y, 6)) == (-4.99, 1.0)


def detector(offset):
    """BayMarkerDetector.fit on a stub: the lidar at the odom origin, no TF, no ROS graph."""
    published = []
    d = SimpleNamespace(
        markers={'bay': {'pose': (0, 0, 0), 'width': W, 'depth': D}}, line_tol=0.008, max_rms=0.006,
        out_frame='odom', dock_offset=offset, found=0, missed=0, last_why='', skip={}, max_gap=0.0,
        lidar_in_odom=lambda ts: (0.0, 0.0, 0.0), pub=SimpleNamespace(publish=published.append),
        get_logger=lambda: SimpleNamespace(warn=lambda *a, **k: None))
    d.fit = lambda scan, ts, best: BayMarkerDetector.fit(d, scan, ts, best)
    d.miss_diag = lambda *a, **k: None
    return d, published


def laser_scan(pts):
    n = int(round((AMAX - AMIN) / STEP)) + 1
    ranges = np.full(n, np.inf)
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    ranges[np.round((ang - AMIN) / STEP).astype(int)] = np.hypot(pts[:, 0], pts[:, 1])
    s = LaserScan()
    s.angle_min, s.angle_increment, s.range_min, s.range_max = AMIN, STEP, 0.05, 40.0
    s.ranges = ranges.tolist()
    s.header.stamp.sec = 100
    return s


def test_node_publishes_the_corrected_pose_and_tracks_the_measured_one():
    true = (1.0, 0.02, math.radians(2.0))
    scan = laser_scan(biased_points(true, 0.012))
    pred = (1.0, 'bay', (true[0] + 0.03, true[1], true[2]), {'width': W, 'depth': D})   # (dist, name, pose, marker)
    raw, raw_pub = detector(0.0)
    cal, cal_pub = detector(0.012)
    raw.fit(scan, 100.0, pred)
    cal.fit(scan, 100.0, pred)
    assert len(raw_pub) == len(cal_pub) == 1
    err = lambda m: math.hypot(m.pose.position.x - true[0], m.pose.position.y - true[1])
    assert err(raw_pub[0]) == pytest.approx(0.012, abs=0.0015)     # uncalibrated: 12 mm off
    assert err(cal_pub[0]) < 0.001                                  # calibrated: < 1 mm
    # tracking keeps predicting from the measured pose (the marker's real apparent place), not the published one
    assert cal.last_det[1:4] == pytest.approx(raw.last_det[1:4])
