"""A station that restarts in the middle of a transfer goes on from its state file: never a second carton for one task."""
import json

import pytest
import rclpy

from open_amr_msgs.msg import ArmCellState, RobotState
import open_amr_swarm.station_agent as station_agent
from open_amr_swarm.station import DEPALLETIZE, FAULT, PREPARE
from open_amr_swarm.station_agent import StationAgent

from test_station_lost_goal import Clock, Fut


@pytest.fixture
def boot(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(station_agent, 'wallclock', clock)
    g = tmp_path / 'g.geojson'
    g.write_text(json.dumps({'features': [
        {'type': 'Feature', 'properties': {'id': 0, 'metadata': {'name': 'receiving_bay', 'kind': 'bay'}},
         'geometry': {'type': 'Point', 'coordinates': [0.0, 0.0]}}]}))
    made = []

    def start(cell='true'):
        for s in made:
            s.destroy_node()
        made.clear()
        if rclpy.ok():
            rclpy.shutdown()
        rclpy.init(args=['--ros-args', '-p', f'graph:={g}', '-p', f'cell:={cell}', '-p', 'pallets:=[5, 5]',
                         '-p', f'state_file:={tmp_path / "s.json"}'])
        s = StationAgent()
        s.clock, s.t, s.sent, s.states = clock, clock.t, [], []
        s.now = lambda: clock.t
        if cell == 'true':
            s.client.server_is_ready = lambda: True
            s.client.send_goal_async = lambda g, feedback_callback=None: s.sent.append(g) or Fut()
        made.append(s)
        return s
    start.file = tmp_path / 's.json'
    yield start
    for s in made:
        s.destroy_node()
    rclpy.shutdown()


def beat(s, state=ArmCellState.READY, cycles=0, phase='', robot=True):
    """0.5 s later: the cell's heartbeat, a robot waiting at the bay, one tick."""
    s.clock.t += 0.5
    s.on_cell(ArmCellState(state=state, cycles=cycles, phase=phase))
    if robot:
        s.on_state(RobotState(robot_id='amr_1', task_id='t1', last_node=0, status=RobotState.AT_STATION))
    s.tick()


def serving(boot):
    """A station that has just sent the job for t1 (cell count 7), then dies."""
    s = boot()
    beat(s, cycles=7)
    beat(s, cycles=7)
    assert s.sent[-1].kind == DEPALLETIZE and s.st.pallets == [4, 5]
    return s


def test_completed_while_down_is_served_not_repeated(boot):
    serving(boot)
    s = boot()
    for _ in range(4):
        beat(s, cycles=8)
    assert s.st.served == 't1' and s.st.transfers == 1
    assert all(g.kind == PREPARE for g in s.sent)               # the next carton may be prepared; none for t1
    assert sum(s.st.pallets) + len(s.sent) == 9


def test_still_running_is_followed_to_its_end(boot):
    serving(boot)
    s = boot()
    beat(s, ArmCellState.BUSY, 7, 'picking')
    assert not s.sent and s.st.served == ''
    beat(s, ArmCellState.BUSY, 7, 'deck_clear')
    assert s.st.served == 't1'
    beat(s, cycles=8)
    assert s.st.transfers == 1 and all(g.kind == PREPARE for g in s.sent)


def test_a_goal_the_cell_never_ran_is_sent_again(boot):
    serving(boot)
    s = boot()
    for _ in range(3):
        beat(s, cycles=7)
    assert [g.kind for g in s.sent] == [DEPALLETIZE] and s.st.pallets == [4, 5]


def test_both_restarted_needs_a_person(boot):
    serving(boot)
    s = boot()
    for _ in range(4):
        beat(s, cycles=0)
    assert not s.sent and s.st.state == FAULT and 'check where that carton is' in s.bad_state
    s = boot()                                                   # and it stays so over another restart
    for _ in range(4):
        beat(s, cycles=0)
    assert not s.sent and s.st.state == FAULT


def test_the_carton_on_the_tool_and_the_stock_survive(boot):
    s = boot()
    beat(s, cycles=3, robot=False)
    beat(s, cycles=3, robot=False)
    assert s.sent[-1].kind == PREPARE
    s.st.finished(s.clock.t, True, 2)
    s.save()
    s = boot()
    assert s.st.held == (0, 4) and s.st.pallets == [4, 5] and s.st.job is None


def test_an_unreadable_file_keeps_the_station_out_of_service(boot):
    boot.file.write_text('{"station": "arm_')
    s = boot()
    for _ in range(3):
        beat(s)
    assert not s.sent and s.st.state == FAULT


def test_timed_station_gives_the_interrupted_carton_back(boot):
    s = boot('false')
    s.on_state(RobotState(robot_id='amr_1', task_id='t1', last_node=0, status=RobotState.AT_STATION))
    s.tick()
    assert s.st.pallets == [4, 5]
    assert boot('false').st.pallets == [5, 5]
