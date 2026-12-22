"""A battery whose charge level is missing (NaN) or stops arriving must not leave the robot working until it is empty
(audit 2026-12-22: every comparison with NaN is false, so neither the low-battery rule nor the empty stop fired)."""
import json
import math

import pytest
import rclpy
from sensor_msgs.msg import BatteryState

from open_amr_swarm.agent import SwarmAgent


@pytest.fixture
def agent(tmp_path):
    feats = [{'type': 'Feature', 'properties': {'id': i, 'metadata': {'name': f'n{i}', 'kind': 'aisle_bay'}},
              'geometry': {'type': 'Point', 'coordinates': [1.0 * i, 0.0]}} for i in range(8)]
    feats += [{'type': 'Feature', 'properties': {'id': 100 + i, 'startid': i, 'endid': i + 1, 'metadata': {'kind': 'aisle'}},
               'geometry': {'type': 'MultiLineString', 'coordinates': [[[i, 0], [i + 1, 0]]]}} for i in range(7)]
    g = tmp_path / 'g.geojson'
    g.write_text(json.dumps({'features': feats}))
    rclpy.init(args=['--ros-args', '-p', f'graph:={g}', '-p', 'robot_id:=amr_0'])
    a = SwarmAgent()
    a.sent = []
    a.send = lambda pub, msg: a.sent.append(msg)
    a.pose, a.last_node, a.reserved, a.synced = (0.0, 0.0, 0.0), 0, [0], True
    yield a
    a.destroy_node()
    rclpy.shutdown()


def level(a, soc, t):
    a.now = lambda: t
    a.on_battery(BatteryState(percentage=soc))
    a.check_battery()


def test_nan_keeps_the_last_level_and_sends_the_robot_to_charge(agent):
    level(agent, 0.8, 100.0)
    for t in (101.0, 105.0):
        level(agent, math.nan, t)
    assert agent.battery == pytest.approx(0.8) and agent.available()          # a short gap changes nothing
    level(agent, math.nan, 111.0)
    assert agent.must_charge and not agent.available() and agent.battery == pytest.approx(0.8)
    level(agent, 0.9, 112.0)
    assert not agent.must_charge and agent.available()


def test_nan_from_the_start(agent):
    level(agent, math.nan, 100.0); level(agent, math.nan, 111.0)
    assert agent.must_charge


def test_silence_after_a_valid_level(agent):
    level(agent, 0.8, 100.0)
    agent.now = lambda: 111.0
    agent.check_battery()
    assert agent.must_charge


def test_no_bms_means_no_energy_rules(agent):
    agent.now = lambda: 1000.0
    agent.check_battery()
    assert not agent.must_charge and agent.available()
