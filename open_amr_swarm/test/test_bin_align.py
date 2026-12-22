"""bin_align.measure on ray-cast scans of a rack aisle (nanoScan3 at the robot's nose, 230 deg, 0.17 deg, noise)."""
import math

import numpy as np
import pytest

from open_amr_swarm import bin_align as ba

MOUNT = (0.466, 0.0, 0.0)


def boxes(w=0.9, bins_before=4, bins_after=3, extra=()):
    """Axis-aligned boxes (x0, y0, x1, y1), the target bin's centre at x = 0."""
    x0, x1 = -1.5 * bins_before - 0.75, 1.5 * bins_after + 0.75
    out = list(extra)
    for s in (-1, 1):
        lo, hi = sorted((s * (w + 0.1), s * (w + 0.8)))
        out.append((x0, lo, x1, hi))
        for k in range(bins_before + bins_after + 2):
            c = x0 + 1.5 * k
            lo, hi = sorted((s * w, s * (w + 0.8)))
            out.append((c - 0.05, lo, c + 0.05, hi))
    return np.array(out)


def scan(ahead, left=0.0, yaw=0.0, sigma=0.008, seed=0, bx=None, step=0.17):
    """Robot at (-ahead, left, yaw) in the bin's frame."""
    bx = boxes() if bx is None else bx
    ang = np.radians(np.arange(-115, 115, step))
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy = -ahead + c * MOUNT[0], left + s * MOUNT[0]
    dx, dy = np.cos(ang + yaw)[:, None], np.sin(ang + yaw)[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (bx[None, :, 0] - ox) / dx, (bx[None, :, 2] - ox) / dx
        t3, t4 = (bx[None, :, 1] - oy) / dy, (bx[None, :, 3] - oy) / dy
    near = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
    far = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
    d = np.where((near <= far) & (near > 0), near, np.inf).min(1)
    d = d + np.random.default_rng(seed).normal(0, sigma, len(d))
    return ba.scan_points(d, ang[0], math.radians(step), MOUNT)


@pytest.mark.parametrize('ahead', [-0.2, -0.05, 0.0, 0.03, 0.12, 0.23, 0.32])
@pytest.mark.parametrize('left,yaw', [(0.0, 0.0), (0.06, 1.5), (-0.08, -2.5)])
def test_offset_within_5_mm(ahead, left, yaw):
    for seed in range(3):
        m = ba.measure(scan(ahead, left, math.radians(yaw), seed=seed))
        if m is None and ahead < -0.1:
            continue                                    # that far past, no answer is allowed; a wrong one is not
        assert m is not None and m['posts'] >= 2
        # past the bin the rear posts leave the scanner's sector: coarser, and measured again after the correction
        assert abs(m['ahead'] - ahead) < (0.005 if ahead > -0.1 else 0.012), m
        assert abs(m['left'] - left) < 0.01 and abs(math.degrees(m['yaw']) - yaw) < 0.6


def test_works_in_an_aisle_of_another_width():
    m = ba.measure(scan(0.15, bx=boxes(w=0.8)))
    assert abs(m['ahead'] - 0.15) < 0.005 and abs(m['half_width'] - 0.8) < 0.01


def test_first_and_last_bin_of_an_aisle():
    for b, a in ((0, 7), (7, 0)):
        m = ba.measure(scan(0.18, bx=boxes(bins_before=b, bins_after=a)))
        assert abs(m['ahead'] - 0.18) < 0.005


def test_something_standing_in_the_aisle_does_not_shift_it():
    m = ba.measure(scan(0.14, bx=boxes(extra=[(0.75, 0.5, 1.0, 0.8)])))
    assert m is None or abs(m['ahead'] - 0.14) < 0.008


def test_things_flush_with_the_posts_never_give_a_wrong_answer():
    rng, answers = np.random.default_rng(7), 0
    for k in range(30):
        a, extra = rng.uniform(-0.05, 0.3), []
        for s in (-1, 1):
            x, w, y = rng.uniform(-0.7, 0.5), rng.uniform(0.1, 0.5), sorted((s * 0.9, s * 1.0))
            extra.append((x, y[0], x + w, y[1]))
        m = ba.measure(scan(a, seed=k, bx=boxes(extra=extra)))
        answers += m is not None
        assert m is None or abs(m['ahead'] - a) < 0.015, (a, m)
    assert answers > 5


def test_no_answer_where_there_is_no_rack():
    assert ba.measure(scan(0.1, bx=np.array([(-9, 0.9, 9, 1.5), (-9, -1.5, 9, -0.9)]))) is None     # plain walls
    assert ba.measure(scan(0.1, bx=np.array([(-9, 0.9, 9, 1.5)]))) is None                          # one side
    assert ba.measure(np.zeros((0, 2))) is None
