"""At a bin the agent measures its offset on the rack's uprights, creeps onto the bin, measures again, then transfers."""
import json
import math

import pytest
import rclpy
from sensor_msgs.msg import LaserScan
from nav2_msgs.action import BackUp, DriveOnHeading

from open_amr_msgs.msg import RobotState, Task, Transfer
from open_amr_swarm import agent as mod
from open_amr_swarm.agent import Leg, SwarmAgent


class Handle:
    def __init__(self, accepted=True):
        self.accepted, self.cancelled, self.done = accepted, 0, None

    def cancel_goal_async(self):
        self.cancelled += 1

    def get_result_async(self):
        h = self

        class F:
            def add_done_callback(self, cb):
                h.done = lambda: cb(None)
        return F()


class Client:
    def __init__(self):
        self.goals, self.handle, self.answer = [], None, True

    def server_is_ready(self):
        return True

    def send_goal_async(self, g):
        self.goals.append(g)
        c = self

        class F:
            def result(self):
                return c.handle

            def add_done_callback(self, cb):
                if c.answer:
                    c.handle = Handle()
                    cb(self)
                else:
                    c.late = lambda: (setattr(c, 'handle', Handle()), cb(self))
        return F()


@pytest.fixture
def agent(tmp_path, monkeypatch):
    feats = [{'type': 'Feature', 'properties': {'id': i, 'metadata': {'name': f'n{i}', 'kind': 'aisle_bay'}},
              'geometry': {'type': 'Point', 'coordinates': [1.0 * i, 0.0]}} for i in range(3)]
    feats += [{'type': 'Feature', 'properties': {'id': 100 + i, 'startid': i, 'endid': i + 1, 'metadata': {'kind': 'aisle'}},
               'geometry': {'type': 'MultiLineString', 'coordinates': [[[i, 0], [i + 1, 0]]]}} for i in range(2)]
    g = tmp_path / 'g.geojson'
    g.write_text(json.dumps({'features': feats}))
    rclpy.init(args=['--ros-args', '-p', f'graph:={g}', '-p', 'robot_id:=amr_0', '-p', 'fleet:=["amr_0"]',
                     '-p', 'bin_align:=true'])
    a = SwarmAgent()
    a.t = 10.0
    a.now = lambda: a.t
    a.scan_mount = (0.466, 0.0, 0.0)
    a.drive_client, a.backup_client = Client(), Client()
    a.sent = []
    a.send = lambda pub, m: a.sent.append(m)
    a.task = Task(task_id='t1', bin_id='b')
    a.leg = Leg(1, a.bin_dwell, RobotState.TO_PICK, transfer=Transfer.BIN_TO_ROBOT)
    a.ahead = []                                        # what the next measurements say
    monkeypatch.setattr(mod, 'measure', lambda pts, rack: a.ahead.pop(0) if a.ahead else None)
    yield a
    a.destroy_node()
    rclpy.shutdown()


def tick(a, dt=0.5, scan=True):
    a.t += dt
    if scan:
        a.align_scan = LaserScan(ranges=[1.0], angle_increment=0.1)
        a.align_scan.header.stamp.sec, a.align_scan.header.stamp.nanosec = int(a.t), int(a.t % 1 * 1e9)
    a.align()


def see(x):
    return {'ahead': x}


def test_creeps_forward_measures_again_then_transfers(agent):
    a = agent
    a.arrived()
    assert a.phase == 'aligning' and not a.sent and a.align_sub is not None
    a.ahead = [see(0.17), see(0.004)]
    tick(a)
    g = a.drive_client.goals[0]
    assert isinstance(g, DriveOnHeading.Goal) and g.target.x == pytest.approx(0.17)
    tick(a)
    assert len(a.drive_client.goals) == 1 and a.ahead        # still moving: nothing measured
    a.drive_client.handle.done()
    tick(a, 0.1)
    assert a.phase == 'aligning'                             # a standstill first
    tick(a)
    assert a.phase == 'dwelling' and a.sent[0].kind == Transfer.BIN_TO_ROBOT and a.align_sub is None


def test_past_the_bin_backs_up(agent):
    a = agent
    a.arrived()
    a.ahead = [see(-0.06)]
    tick(a)
    assert isinstance(a.backup_client.goals[0], BackUp.Goal) and a.backup_client.goals[0].target.x == pytest.approx(0.06)


def test_a_scan_from_before_the_standstill_is_not_used(agent):
    a = agent
    a.arrived()
    a.ahead = [see(0.1)]
    tick(a, 0.1)
    assert a.ahead and not a.drive_client.goals


def test_no_view_of_the_posts_transfers_after_the_timeout(agent):
    a = agent
    a.arrived()
    for _ in range(45):
        if a.phase == 'aligning':
            tick(a)
    assert a.phase == 'dwelling' and len(a.sent) == 1


def test_gives_up_after_the_tries(agent):
    a = agent
    a.arrived()
    a.ahead = [see(0.05)] * 9
    for _ in range(12):
        if a.phase == 'aligning':
            tick(a)
            if a.drive_client.handle and a.drive_client.handle.done:
                a.drive_client.handle.done()
    assert a.phase == 'dwelling' and len(a.drive_client.goals) == a.align_tries


def test_lost_acknowledgement_measures_again_and_the_late_goal_is_cancelled(agent):
    a = agent
    a.arrived()
    a.ahead, a.drive_client.answer = [see(0.1), see(0.1)], False
    tick(a)
    tick(a, 3.0)
    assert len(a.drive_client.goals) == 1                    # it may be driving: not measured yet
    tick(a, 4.0)
    tick(a)
    assert len(a.drive_client.goals) == 2
    first = a.drive_client
    a.align_req.clear()
    first.late()
    assert first.handle.cancelled == 1


def test_dropping_the_task_stops_the_move_and_the_scan(agent):
    a = agent
    a.arrived()
    a.ahead = [see(0.2)]
    tick(a)
    h = a.drive_client.handle
    a.abort_task()
    assert h.cancelled == 1 and a.align_sub is None and a.phase != 'aligning'


def test_pause_stops_the_creep(agent):
    a = agent
    a.arrived()
    a.ahead = [see(0.2)]
    tick(a)
    a.paused_me = True
    tick(a)
    assert a.drive_client.handle.cancelled == 1 and a.phase == 'aligning'


def test_a_fit_far_from_the_map_pose_is_not_followed(agent):
    a = agent
    a.pose = (0.3, 0.0, 0.0)                                # bin at 1.0: 0.7 m ahead by the map
    a.arrived()
    a.ahead = [see(0.2)]
    tick(a)
    assert a.phase == 'dwelling' and not a.drive_client.goals


def test_the_moves_are_bounded_in_total(agent):
    a = agent
    a.arrived()
    a.ahead = [see(0.2), see(0.2)]
    tick(a)
    a.drive_client.handle.done()
    tick(a)
    assert a.phase == 'dwelling' and len(a.drive_client.goals) == 1


def test_retargeted_while_aligning_drives_to_the_new_bin(agent):
    a = agent
    a.task = Task(task_id='t1', bin_id='b', dest_id='n1')
    a.loaded = True
    a.leg = Leg(1, a.bin_dwell, RobotState.TO_DROP, transfer=Transfer.ROBOT_TO_BIN)
    a.arrived()
    a.ahead = [see(0.2)]
    tick(a)
    h = a.drive_client.handle
    a.on_task(Task(task_id='t1', bin_id='c', dest_id='n2', round=0))
    assert h.cancelled == 1 and a.phase == 'retry' and a.legs[0].target == 2 and not a.sent


def test_off_by_default_and_not_at_a_station(agent):
    a = agent
    a.leg = Leg(1, 8.0, RobotState.TO_DROP, station=True)
    a.arrived()
    assert a.phase == 'dwelling'
    a.bin_align, a.leg = False, Leg(1, 6.0, RobotState.TO_PICK, transfer=Transfer.BIN_TO_ROBOT)
    a.arrived()
    assert a.phase == 'dwelling' and math.isclose(a.dwell_until, a.t + 6.0)
