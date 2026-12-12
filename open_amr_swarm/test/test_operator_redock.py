"""ACK_FAULT for a robot docked at an arm bay whose arm is out of service (c75_real, 2026-12-12: amr_2 docked 15.3 mm off
the receiving bay, the arm entered, the safety plane tripped and held the arm in the bay volume; the cell stayed STOPPED
for the rest of the shift because the robot waited for its carton and the stop only clears when the robot is elsewhere).
The robot backs out and docks again, and its task stays. An arm that works, or a robot that is not docked there, is not
disturbed by the acknowledgement."""
import json
import time as wallclock

import pytest
import rclpy
from builtin_interfaces.msg import Time as TimeMsg

from open_amr_msgs.msg import OperatorCommand, RobotState, StationState
from open_amr_swarm.agent import Leg, SwarmAgent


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
    a.route, a.docking, a.next_idx = [0, 1, 2, 3, 4], True, 5            # docked at the bay n4, leg finished
    a.leg = Leg(4, 5.0, RobotState.TO_PICK, station=True)
    a.phase, a.status, a.docked, a.loaded, a.last_node = 'dwelling', RobotState.AT_STATION, True, True, 4
    a.pose = (4.0, 0.0, 0.0)
    a.undock_sent = []
    a.undock_client.send_goal_async = lambda g: a.undock_sent.append(g) or \
        type('F', (), {'add_done_callback': lambda s, cb: None})()
    yield a
    a.destroy_node()
    rclpy.shutdown()


def station(a, state):
    a.stations[4] = (StationState(state=state), wallclock.monotonic())


def ack(a, target='amr_0'):
    a.on_operator(OperatorCommand(command=OperatorCommand.ACK_FAULT, target=target, issued_by='shift operator',
                                  stamp=TimeMsg(sec=1)))


def test_docked_robot_at_a_station_out_of_service_backs_out_to_dock_again(agent):
    a = agent
    station(a, StationState.FAULT)
    ack(a)
    assert len(a.undock_sent) == 1 and a.dock_state == 'undocking'
    assert a.phase == 'driving' and a.status == RobotState.TO_PICK and not a.docked
    assert a.next_idx == 4 and a.last_node == 3                         # the state of a robot about to dock
    assert not a.loaded and a.dock_fails == 0                           # waits empty: nothing was put on the deck
    a.on_undock_done(type('F', (), {'result': lambda s: type('R', (), {
        'status': 4, 'result': type('X', (), {'success': True, 'error_code': 0})()})()})(), 'n4')
    assert a.dock_state == 'retry'                                      # then the ordinary dock from the staging pose


def test_station_that_works_is_not_disturbed(agent):
    a = agent
    station(a, StationState.BUSY)
    ack(a)
    assert a.undock_sent == [] and a.phase == 'dwelling' and a.docked and a.loaded


def test_unheard_station_counts_as_out_of_service(agent):
    ack(agent)                                                          # no heartbeat at all
    assert len(agent.undock_sent) == 1


def test_carton_on_the_deck_keeps_the_loaded_flag(agent):
    a = agent
    a.deck_load = 1
    station(a, StationState.FAULT)
    ack(a)
    assert len(a.undock_sent) == 1 and a.loaded


def test_someone_elses_acknowledgement_is_ignored(agent):
    station(agent, StationState.FAULT)
    ack(agent, 'amr_1')
    assert agent.undock_sent == [] and agent.docked


def test_not_at_a_station_leg_nothing_to_retry(agent):
    a = agent
    a.leg = Leg(4, 5.0, RobotState.TO_PICK)                             # a bin, not an arm bay
    station(a, StationState.FAULT)
    ack(a)
    assert a.undock_sent == [] and a.docked
