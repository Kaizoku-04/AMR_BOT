"""Claims, ends and withdrawals the WMS or a robot never heard (audit 2026-12-22). Every message is sent once, so each
case has to repair itself from the heartbeats."""
import pytest
from builtin_interfaces.msg import Time
from open_amr_msgs.msg import Claim, RobotState, Transfer

from open_amr_wms.core import Wms
from open_amr_wms.orders import Orders
from open_amr_wms.store import Store

import yaml

from conftest import NODES as NODES_FILE

NODES = yaml.safe_load(open(NODES_FILE))
NODES = NODES.get("nodes", NODES)


class Rig:
    def __init__(self, orders=False, **kw):
        self.t, self.sent, self.loaded = 10.0, [], set()
        store = Store()
        src = Orders(store) if orders else None
        self.w = Wms(NODES, publish=lambda topic, m: self.sent.append((topic, m)), now=lambda: self.t, store=store,
                     source=src, station_wait_s=0.0, open_tasks=1, **kw)

    def beat(self, seconds, step=0.5, **shows):
        """Heartbeats for `seconds`; shows: robot -> task_id or (task_id, round)."""
        end = self.t + seconds
        while self.t < end:
            self.t += step
            for r, v in shows.items():
                tid, rnd = v if isinstance(v, tuple) else (v, 0)
                self.w.on_state(RobotState(robot_id=r, task_id=tid, task_round=rnd, loaded=r in self.loaded,
                                           stamp=Time(sec=int(self.t))))
            self.w.tick()

    def claim(self, robot, tid, action=Claim.CLAIM, round=0, by=''):
        self.w.on_claim(Claim(resource_type=Claim.TASK, resource_id=tid, robot_id=robot, action=action, round=round,
                              by=by))

    def claims(self, action):
        return [m for topic, m in self.sent if topic == '/swarm/claims' and m.action == action]


@pytest.fixture
def rig():
    r = Rig()
    r.w.tick(); r.t += 1; r.w.tick()
    r.tid = r.w.open_ids()[0]
    return r


@pytest.mark.parametrize('order', [('amr_4', 'amr_1'), ('amr_1', 'amr_4')])
def test_two_claims_go_to_the_robot_the_fleet_keeps(rig, order):
    for r in order:
        rig.claim(r, rig.tid)
    assert rig.w.meta[rig.tid]['robot'] == 'amr_1'           # liveness.outranks: lower id in the same round
    rig.beat(20, amr_1=rig.tid, amr_4='')
    assert rig.w.meta[rig.tid]['robot'] == 'amr_1' and not rig.claims(Claim.RELEASE)


def test_only_the_losers_claim_heard_the_winner_keeps_the_task(rig):
    rig.claim('amr_4', rig.tid)
    rig.beat(20, amr_1=rig.tid, amr_4='')
    assert rig.w.meta[rig.tid]['robot'] == 'amr_1' and not rig.claims(Claim.RELEASE)


def test_a_box_on_the_deck_is_not_reassigned(rig):
    rig.claim('amr_4', rig.tid)
    rig.w.on_transfer(Transfer(task_id=rig.tid, robot_id='amr_4', kind=Transfer.BIN_TO_ROBOT))
    rig.claim('amr_1', rig.tid)
    assert rig.w.meta[rig.tid]['robot'] == 'amr_4'


def test_lost_release_or_agent_restart_reoffers_and_tells_the_peers(rig):
    rig.claim('amr_2', rig.tid)
    rig.beat(3, amr_2=rig.tid)
    rig.beat(8, amr_2='')
    assert rig.w.meta[rig.tid]['robot'] == 'amr_2'           # not before lost_end_s
    rig.beat(6, amr_2='')
    m = rig.w.meta[rig.tid]
    assert m['claimed'] is None and m['round'] >= 1 and not m['stranded']
    rel = rig.claims(Claim.RELEASE)
    assert [(c.robot_id, c.by) for c in rel] == [('amr_2', 'wms')]      # peers drop the claim they remember


def test_lost_done_with_a_box_asks_a_person(rig):
    rig.claim('amr_2', rig.tid)
    rig.w.on_transfer(Transfer(task_id=rig.tid, robot_id='amr_2', kind=Transfer.BIN_TO_ROBOT))
    rig.beat(15, amr_2='')
    m = rig.w.meta[rig.tid]
    assert m['stranded'] and m['verify'] and m['done'] is None


def test_a_silent_robot_is_left_to_the_silent_robot_rules(rig):
    rig.claim('amr_2', rig.tid)
    rig.beat(1, amr_2='')
    rig.beat(30, amr_0='')
    assert rig.w.meta[rig.tid]['robot'] == 'amr_2' and not rig.claims(Claim.RELEASE)


def test_a_late_release_of_an_earlier_round_does_not_free_the_new_claim(rig):
    rig.claim('amr_2', rig.tid, round=3)
    rig.claim('amr_2', rig.tid, action=Claim.RELEASE, round=2, by='amr_0')
    assert rig.w.meta[rig.tid]['robot'] == 'amr_2'


def test_reoffer_by_a_person_releases_the_old_claim_for_the_peers(rig):
    rig.claim('amr_2', rig.tid)
    rig.w.strand(rig.tid, 'test')
    rig.w.resolve(rig.tid, 'reoffer', 'ana', 'box back in its bin')
    assert [(c.robot_id, c.by) for c in rig.claims(Claim.RELEASE)] == [('amr_2', 'wms')]


def test_withdrawn_but_delivered_order_box_is_picked_once():
    r = Rig(orders=True)
    src = r.w.source
    sku = next(b['sku'] for b in r.w.bins.values() if b['full'])
    src.add_order('O1', 'ACME', [(sku, 1)], cutoff_s=5000, now=r.t)
    r.w.open_target = 1
    r.w.tick(); r.t += 1; r.w.tick()
    t1 = next(k for k, m in r.w.live() if m.get('order') == 'O1')
    assert r.w.withdraw(t1, 'blocked')
    r.t += 1; r.w.tick()
    t2 = next(k for k, m in r.w.live() if m.get('order') == 'O1')       # the line was given to a second task
    r.claim('amr_2', t1, action=Claim.DONE)
    line = src.orders['O1']['lines'][0]
    assert (line['picked'], line['assigned']) == (1, 0) and src.orders['O1']['state'] == 'SHIPPED'
    assert r.w.meta[t2]['cancelled'] and not r.w.meta[t1]['cancelled'] and r.w.cancelled == 1


def test_withdrawn_but_delivered_asn_box_is_received_once():
    r = Rig(orders=True)
    src = r.w.source
    src.add_asn('A1', 'S', [('SKU-A', 'B1')], now=r.t)
    r.w.tick(); r.t += 1; r.w.tick()
    t1 = next(k for k, m in r.w.live() if m.get('asn') == 'A1')
    r.w.withdraw(t1, 'blocked')
    r.claim('amr_2', t1, action=Claim.DONE)
    a = src.asns['A1']
    assert a['received'] == 1 and a['state'] == 'RECEIVED' and a['requeue'] == []


def test_lost_pickup_and_done_are_not_offered_again(rig):
    """Neither the Transfer nor the DONE arrived: the heartbeats showed the box on the deck."""
    rig.claim('amr_2', rig.tid)
    rig.beat(3, amr_2=rig.tid)
    rig.loaded.add('amr_2'); rig.beat(3, amr_2=rig.tid); rig.loaded.clear()
    rig.beat(15, amr_2='')
    assert rig.w.meta[rig.tid]['stranded'] and not rig.claims(Claim.RELEASE)


def test_a_robot_back_from_a_gap_without_its_task_is_checked_by_a_person(rig):
    rig.claim('amr_2', rig.tid)
    rig.beat(3, amr_2=rig.tid)
    rig.beat(12, amr_0='')                                    # out of contact: it may have picked up and delivered
    rig.beat(15, amr_2='', amr_0='')
    assert rig.w.meta[rig.tid]['stranded'] and not rig.claims(Claim.RELEASE)


def test_a_loaded_holder_keeps_its_record_when_another_robot_shows_the_task(rig):
    rig.claim('amr_2', rig.tid)
    rig.w.on_transfer(Transfer(task_id=rig.tid, robot_id='amr_2', kind=Transfer.BIN_TO_ROBOT))
    rig.beat(8, amr_2='', amr_1=rig.tid)
    assert rig.w.meta[rig.tid]['robot'] == 'amr_2'


def test_task_ids_belong_to_their_database(tmp_path):
    """A lost database starts numbering again: its ids must not be the finished ones the robots remember."""
    db = str(tmp_path / 'wms.db')
    s = Store(db); tag = s.id_tag(); s.set_counter('seq', 5); s.close()
    assert tag and Store(db).id_tag() == tag                               # kept across restarts
    old = Store(str(tmp_path / 'old.db')); old.set_counter('seq', 5)
    assert old.id_tag() == '' and Store().id_tag() == ''                   # running databases keep their numbering
