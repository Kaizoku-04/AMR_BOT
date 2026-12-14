"""A dock accurate in position but off in heading is trimmed by turning on the spot, not backed out (2026-12-14).

The docking server stops on distance only (docking_threshold 0.02 m), so the approach's heading residual stays in the
dock: in 8 Isaac shifts 17 of 160 docks backed out (~70 s each) for 1.5-3.8 deg alone, within 3-6 mm, and
c97_take2's amr_2 gave up after three (-2.9 / -2.1 / -2.0 deg) and waited STUCK for an operator."""
import json
import math

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TransformStamped

from open_amr_swarm.agent import SwarmAgent

BAY = (-14.0, 7.0, math.pi)
TO_DOCK = 0.6


class Fut:
    def __init__(self, value):
        self.value = value

    def add_done_callback(self, cb):
        self.cb = cb

    def result(self):
        return self.value


@pytest.fixture
def agent(tmp_path):
    feats = [{'type': 'Feature', 'properties': {'id': i, 'metadata': {'name': f'n{i}', 'kind': 'aisle_bay'}},
              'geometry': {'type': 'Point', 'coordinates': [1.0 * i, 0.0]}} for i in range(6)]
    feats += [{'type': 'Feature', 'properties': {'id': 100 + i, 'startid': i, 'endid': i + 1, 'metadata': {'kind': 'aisle'}},
               'geometry': {'type': 'MultiLineString', 'coordinates': [[[i, 0], [i + 1, 0]]]}} for i in range(5)]
    g = tmp_path / 'g.geojson'
    g.write_text(json.dumps({'features': feats}))
    rclpy.init(args=['--ros-args', '-p', f'graph:={g}', '-p', 'robot_id:=amr_0', '-p', 'fleet:=["amr_0", "amr_1"]',
                     '-p', 'dock_bays:=true'])
    a = SwarmAgent()
    a.route, a.docking, a.leg, a.next_idx = [0, 1, 2, 3, 4], True, None, 4
    a.undock_sent, a.spins, a.localized = [], [], []
    a.undock_client.send_goal_async = lambda g: a.undock_sent.append(g) or Fut(None)
    a.spin_client.server_is_ready = lambda: True
    a.spin_client.send_goal_async = lambda g: a.spins.append(g) or Fut(None)
    a.localize_at_bay = lambda name: a.localized.append(name)
    a.pose = (4.0, 0.0, 0.0)
    a.dock_state, a.settle_since = 'settling', a.now() - 2.0
    yield a
    a.destroy_node()
    rclpy.shutdown()


def docked(a, short_m=0.003, yaw_off_deg=0.0):
    """odom -> base_footprint: short_m short of the bay and yaw_off_deg off its heading; marker detections where the
    marker really is."""
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = 'odom', 'base_footprint'
    t.transform.translation.x, t.transform.translation.y = BAY[0] + short_m, BAY[1]
    yaw = BAY[2] + math.radians(yaw_off_deg)
    t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    a.tf.lookup_transform = lambda target, source, time: t
    for k in range(25):
        m = PoseStamped()
        m.header.frame_id = 'odom'
        m.pose.position.x, m.pose.position.y = BAY[0] + TO_DOCK * math.cos(BAY[2]), BAY[1]
        m.pose.orientation.z, m.pose.orientation.w = math.sin(BAY[2] / 2), math.cos(BAY[2] / 2)
        a.on_detection(m)


def finish_spin(a, status):
    a.on_trim_done(type('R', (), {'result': lambda s: type('X', (), {'status': status})()})(), 'n4')


def test_heading_only_error_turns_on_the_spot_by_minus_the_error(agent):
    docked(agent, yaw_off_deg=-2.9)                    # c97_take2 amr_2's first attempt
    agent.check_dock('n4')
    assert agent.dock_state == 'trimming' and not agent.undock_sent and agent.dock_fails == 0
    assert len(agent.spins) == 1 and math.degrees(agent.spins[0].target_yaw) == pytest.approx(2.9, abs=0.05)
    finish_spin(agent, GoalStatus.STATUS_SUCCEEDED)
    assert agent.dock_state == 'settling' and agent.settle_since is None    # judged again from a fresh standstill


def test_trimmed_dock_within_tolerance_is_accepted(agent):
    docked(agent, yaw_off_deg=-2.9)
    agent.check_dock('n4')
    finish_spin(agent, GoalStatus.STATUS_SUCCEEDED)
    docked(agent, yaw_off_deg=-0.3)
    agent.settle_since = agent.now() - 2.0
    agent.check_dock('n4')
    assert agent.localized == ['n4'] and not agent.undock_sent


def test_a_failed_spin_backs_out_as_before(agent):
    docked(agent, yaw_off_deg=2.4)
    agent.check_dock('n4')
    finish_spin(agent, GoalStatus.STATUS_ABORTED)
    assert agent.dock_fails == 1 and agent.dock_state == 'undocking'


def test_position_error_or_a_large_heading_error_still_backs_out(agent):
    docked(agent, short_m=0.020, yaw_off_deg=2.0)      # 20 mm > dock_tol 12 mm: a trim cannot fix position
    agent.check_dock('n4')
    assert not agent.spins and agent.dock_state == 'undocking'


def test_heading_beyond_trim_limit_backs_out(agent):
    docked(agent, yaw_off_deg=8.0)                     # > dock_trim_max_deg 6: the approach went wrong, dock again
    agent.check_dock('n4')
    assert not agent.spins and agent.dock_state == 'undocking'


def test_trims_are_limited_per_docking_attempt(agent):
    for _ in range(2):
        docked(agent, yaw_off_deg=2.5)
        agent.dock_state, agent.settle_since = 'settling', agent.now() - 2.0
        agent.check_dock('n4')
        finish_spin(agent, GoalStatus.STATUS_SUCCEEDED)
    docked(agent, yaw_off_deg=2.5)                     # still off after two trims
    agent.settle_since = agent.now() - 2.0
    agent.check_dock('n4')
    assert len(agent.spins) == 2 and agent.dock_state == 'undocking' and agent.dock_fails == 1
