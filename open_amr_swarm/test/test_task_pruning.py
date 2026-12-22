"""Finished tasks leave the auction tables (they grew for the whole shift), and claims nobody holds any more do not block
a task that is offered again (audit 2026-12-22)."""
import json

import pytest
import rclpy
from builtin_interfaces.msg import Time
from open_amr_msgs.msg import Bid, Claim, RobotState, Task

from open_amr_swarm.agent import SwarmAgent


@pytest.fixture
def agent(tmp_path):
    feats = [{'type': 'Feature', 'properties': {'id': i, 'metadata': {'name': f'n{i}', 'kind': 'aisle_bay'}},
              'geometry': {'type': 'Point', 'coordinates': [1.0 * i, 0.0]}} for i in range(3)]
    feats += [{'type': 'Feature', 'properties': {'id': 100 + i, 'startid': i, 'endid': i + 1, 'metadata': {'kind': 'aisle'}},
               'geometry': {'type': 'MultiLineString', 'coordinates': [[[i, 0], [i + 1, 0]]]}} for i in range(2)]
    g = tmp_path / 'g.geojson'
    g.write_text(json.dumps({'features': feats}))
    rclpy.init(args=['--ros-args', '-p', f'graph:={g}', '-p', 'robot_id:=amr_0', '-p', 'fleet:=["amr_0", "amr_1"]'])
    a = SwarmAgent()
    a.started = []
    a.claim_and_start = lambda t: a.started.append(t.task_id)
    yield a
    a.destroy_node()
    rclpy.shutdown()


def task(tid='t1', rnd=0):
    return Task(task_id=tid, round=rnd, type=Task.FETCH_FROM_BIN, origin_id='n0', dest_id='n1', stamp=Time(sec=1))


def claim(tid, action, robot='amr_1', rnd=0, by=''):
    return Claim(resource_type=Claim.TASK, resource_id=tid, robot_id=robot, action=action, round=rnd, by=by)


@pytest.mark.parametrize('end', [Claim.DONE, Claim.CANCEL])
def test_a_finished_task_leaves_every_table_and_stays_finished(agent, end):
    a = agent
    for r in range(3):
        a.on_task(task(rnd=r))
        a.on_bid(Bid(task_id='t1', round=r, robot_id='amr_1', cost=5.0))
    a.on_claim(claim('t1', end))
    a.auction()
    assert not a.tasks and not a.bids and not a.decided and not a.my_bids and 't1' not in a.first_seen
    a.on_task(task(rnd=1)); a.on_bid(Bid(task_id='t1', round=1, robot_id='amr_0', cost=1.0))     # late duplicates
    a.auction()
    assert not a.tasks and not a.bids and not a.started


def test_an_end_heard_before_the_offer(agent):
    agent.on_claim(claim('t1', Claim.CANCEL)); agent.on_task(task())
    assert not agent.tasks


def test_a_task_withdrawn_inside_the_bid_window_is_not_started(agent):
    agent.on_task(task()); agent.on_bid(Bid(task_id='t1', round=0, robot_id='amr_0', cost=1.0))
    agent.on_claim(claim('t1', Claim.CANCEL, robot='', by='wms'))
    agent.now = lambda: 100.0
    agent.auction()
    assert agent.started == []


def test_a_newer_offer_clears_a_claim_nobody_holds(agent):
    agent.on_task(task()); agent.on_claim(claim('t1', Claim.CLAIM))
    agent.on_task(task(rnd=1))
    assert agent.claims['t1'] == 'amr_1'                         # this offer may have crossed the claim
    agent.on_task(task(rnd=2))
    assert 't1' not in agent.claims


def test_a_newer_offer_keeps_the_claim_of_a_robot_on_the_task(agent):
    agent.on_task(task()); agent.on_claim(claim('t1', Claim.CLAIM))
    agent.on_state(RobotState(robot_id='amr_1', task_id='t1', stamp=Time(sec=2)))
    agent.on_task(task(rnd=1))                                   # the WMS missed the claim
    assert agent.claims['t1'] == 'amr_1'


def test_an_offer_from_a_wrong_clock_is_reported(agent):
    said = []
    agent.get_logger = lambda: type('L', (), {'error': lambda s, m, **k: said.append(m), 'warn': lambda s, m, **k: 0,
                                              'info': lambda s, m, **k: 0})()
    agent.now = lambda: 1.2; agent.on_task(task('t1'))
    assert not said
    agent.now = lambda: 8.5; agent.on_task(task('t2'))
    assert 'clocks differ' in said[0]
