"""An outdated map pose is not a position (and not a standstill); a docked robot settles in spite of encoder noise."""
import json
import math
import random

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import TransformStamped

from open_amr_msgs.msg import RobotState
from open_amr_swarm.agent import SwarmAgent


@pytest.fixture
def agent(tmp_path):
    feats = [{'type': 'Feature', 'properties': {'id': i, 'metadata': {'name': f'n{i}', 'kind': 'aisle_bay'}},
              'geometry': {'type': 'Point', 'coordinates': [1.0 * i, 0.0]}} for i in range(3)]
    feats += [{'type': 'Feature', 'properties': {'id': 100 + i, 'startid': i, 'endid': i + 1, 'metadata': {'kind': 'aisle'}},
               'geometry': {'type': 'MultiLineString', 'coordinates': [[[i, 0], [i + 1, 0]]]}} for i in range(2)]
    g = tmp_path / 'g.geojson'
    g.write_text(json.dumps({'features': feats}))
    rclpy.init(args=['--ros-args', '-p', f'graph:={g}', '-p', 'robot_id:=amr_0', '-p', 'fleet:=["amr_0"]'])
    a = SwarmAgent()
    a.t, a.at, a.stamp = 100.0, [0.5, 0.0], None
    a.now = lambda: a.t

    def lookup(target, source, when):
        t = TransformStamped()
        at = a.t if a.stamp is None else a.stamp
        t.header.stamp.sec, t.header.stamp.nanosec = int(at), int(at % 1 * 1e9)
        t.transform.translation.x, t.transform.translation.y = a.at
        t.transform.rotation.w = 1.0
        return t
    a.tf.lookup_transform = lookup
    a.states = []
    a.publish_state = lambda: a.states.append(a.status)
    yield a
    a.destroy_node()
    rclpy.shutdown()


class Handle:
    cancelled = 0

    def cancel_goal_async(self):
        self.cancelled += 1


def test_a_frozen_pose_stops_the_robot_and_a_fresh_one_resumes_it(agent):
    a = agent
    a.tick()
    a.phase, a.status, a.speed_est = 'driving', RobotState.TO_PICK, 0.8
    h = a.follow_handle = Handle()
    a.follow_state, a.follow_end = GoalStatus.STATUS_EXECUTING, 2
    driven = []
    a.drive = lambda: driven.append(a.t)
    a.stamp = a.t                                           # odometry stops here
    a.t += 0.8
    a.tick()
    assert driven and h.cancelled == 0                      # a late transform is no fault
    a.t += 0.4
    n = len(a.states)
    a.tick()
    assert h.cancelled == 1 and a.status == RobotState.STUCK and len(a.states) == n + 1
    assert a.follow_end is None                             # so drive() sends the path again
    assert a.speed_est > 0.0                                # frozen is not standing still
    a.t += 5.0
    a.tick()
    assert h.cancelled == 1 and len(driven) == 1
    a.stamp = None
    a.tick()
    assert len(driven) == 2 and a.status == RobotState.TO_PICK


def test_a_static_transform_has_no_age(agent):
    a = agent
    a.stamp = 0.0
    a.tick()
    assert a.stale_status is None and a.pose is not None


def settle(a, move, ticks=60):
    """[time to settle or None]"""
    a.dock_state, a.settle_since, a.settle_at, a.settle_t0 = 'settling', None, None, a.t
    for _ in range(ticks):
        a.t += 0.2
        move()
        if a.settled():
            return a.t - a.settle_t0
    return None


def test_settles_with_encoder_noise_and_not_while_creeping(agent):
    a, rng = agent, random.Random(1)

    def noise():
        a.at = [0.5 + rng.gauss(0, 0.0004), rng.gauss(0, 0.0004)]
        a.speed_est = 0.002                                 # never exactly zero on a real robot
    assert settle(a, noise) < 2.0

    def creep():
        a.at = [a.at[0] + 0.005, 0.0]                       # 25 mm/s
    assert settle(a, creep) is None


def test_a_dock_that_never_comes_to_rest_is_a_failed_dock(agent):
    a = agent
    a.docking, a.dock_name, a.route = True, 'n1', [0, 1]
    a.dock_state, a.settle_since, a.settle_at, a.settle_t0 = 'settling', None, None, a.t
    failed = []

    def fail(name, why, *_):
        failed.append(why)
        a.dock_state = 'undocking'
    a.dock_failed = fail
    for k in range(70):
        a.t += 0.2
        a.at = [0.5 + 0.01 * (k % 2), 0.0]
        a.final_reached(0.5, 0.0)
    assert len(failed) == 1 and math.isclose(a.settle_since - a.settle_t0, 10.2, abs_tol=0.3)
