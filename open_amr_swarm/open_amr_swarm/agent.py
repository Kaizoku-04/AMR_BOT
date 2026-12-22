"""swarm_agent: one per robot, identical code everywhere, no central coordinator.

Behaviours (design: OpenAMR notes/Swarm Design.md, notes/Mission Design.md):
  heartbeat   RobotState on /swarm/state at 5 Hz: pose, status, task, route, reserved lane-graph nodes.
  auction     Tasks appear on /swarm/tasks. Every idle agent bids its estimated time to the task origin on
              /swarm/bids; when the bid window closes (task stamp + window, sim time) every agent applies the same
              rule (lowest cost, then lowest robot id) to the same bids, so all agree on the winner without an
              auctioneer. The winner announces it on /swarm/claims.
  traffic     The agent routes on the lane graph through its own route_server (node ids, never "nearest node"),
              holds lane-graph nodes via traffic.plan_reservations and gives the controller (FollowPath) only
              the stretch of path it holds. Blocked -> it stops before the taken node (YIELDING).
  execution   GOTO / FETCH_FROM_STATION / FETCH_FROM_BIN as legs: drive, transfer, next leg; DONE on /swarm/claims;
              then to a free charger unless it wins another task. At an arm bay the robot waits for the station's
              heartbeat (/swarm/stations) to report its task served; at a bin its own conveyor deck takes bin_dwell_s.
              An empty robot gives its task back (RELEASE) when the arm stays out of service; a loaded one waits.
  energy      Reads the robot's BMS (`battery_state`, sensor_msgs/BatteryState). Bids only on tasks it can finish
              with reserve to spare, charges below `low` until `resume`, tops up whenever idle; chargers claimed
              through `goal_node` in the heartbeat. Rules: energy.py.
  liveness    A silent peer stays where it was last heard (its reserved nodes stay blocked, its charger taken, routes
              avoid it) until heard again or released by an operator (/swarm/operator). Without a quorum of the fleet
              the robot stops at its next held node (ISOLATED). A silent claimant's task is given back by the lowest
              live id; a robot stuck too long gives its own back — never with a box on the deck. Action goals whose
              acknowledgement or result is lost are resent / re-requested. Rules: liveness.py.
Runs in the robot's namespace (/amr_i) with /tf remapped to tf; uses sim time.
"""
import math
import time as wallclock

import rclpy
import rclpy.executors
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rcl_interfaces.msg import SetParametersResult
from rclpy.time import Time
import tf2_ros

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose2D, PoseStamped, PoseWithCovarianceStamped
from builtin_interfaces.msg import Duration
from nav2_msgs.action import BackUp, ComputeRoute, DriveOnHeading, DockRobot, FollowPath, UndockRobot
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import ClearEntireCostmap, DynamicEdges
from nav_msgs.msg import Path
from sensor_msgs.msg import BatteryState, LaserScan
from std_msgs.msg import UInt8
from std_srvs.srv import Trigger
from open_amr_msgs.msg import Bid, Claim, OperatorCommand, RobotState, StationState, Task, Transfer

from . import auction as rules
from .bin_align import Rack, measure, scan_points
from .energy import (ChargeParams, ChargerPeer, DrainEstimator, bid_penalty_s, can_take, evictions, pick_charger,
                     task_need, waiting_for_charger)
from .lane_graph import LaneGraph
from .localization import LocWatch
from .liveness import (LivenessParams, Pending, acked, announcer, ghost_hold, outranks, quorum, reclaimable)
from .traffic import Peer, TrafficParams, plan_reservations, spot_breaker, wait_chain

STATE_QOS = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
EVENT_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                       history=HistoryPolicy.KEEP_LAST)
OPERATOR_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                          history=HistoryPolicy.KEEP_LAST)


def stamp_s(t):
    return t.sec + t.nanosec * 1e-9


def backout_plan(pose, bay, staging, tol, at_bay):
    """How to reverse from `pose` to a bay's staging node: ('undock', d) from the bay itself, ('backup', d) from partway
    out, ('done', 0) already there; d = the distance left along the bay -> staging axis. Nav2's UndockRobot stages
    |staging_x_offset| behind the robot's *current* pose (docking_server.cpp undockRobot), not behind the dock: started
    partway out it overshoots the staging node by that much (fleet run 2026-10-19, chain 33: a dock aborted 0.2 m short
    and a back-out retried after 0.5 m both aimed into the robot waiting at queue_1, 905 for 60 s -> STUCK)."""
    ux, uy = staging[0] - bay[0], staging[1] - bay[1]
    length = math.hypot(ux, uy)
    out = ((pose[0] - bay[0]) * ux + (pose[1] - bay[1]) * uy) / length
    if length - out <= tol:
        return 'done', 0.0
    return ('undock' if out <= at_bay else 'backup'), length - out


def backup_distance(pose, node_xy, base, max_m, margin=0.15):
    """Distance start_recovery backs out. A robot that jammed `proj` m ahead of the node it last left needs more than a
    fixed base to get back out of a sideways pocket (stuck_B4: 0.40 m off aisle_0's axis, 1.54 m past south_w_0: 0.5 m
    re-planned into the same pocket twice): clamp(proj + margin, base, max_m), proj = the pose's distance past that node
    along the robot's heading. proj <= 0 or no node: base."""
    if node_xy is None:
        return base
    x, y, yaw = pose
    proj = (x - node_xy[0]) * math.cos(yaw) + (y - node_xy[1]) * math.sin(yaw)
    if proj <= 0.0:
        return base
    return min(max(proj + margin, base), max_m)


def square_corner(pts, i_node, a, n, c, step=0.05):
    """The sharp lane-graph corner a -> n -> c in place of route_server's smoothed arc around the path pose `i_node`
    (the pose closest to n). pts: path positions [(x, y)]. Returns (i_s, i_e, seg, j): pts[i_s..i_e] (inclusive) are
    replaced by seg [(x, y, yaw)], whose pose j is the corner itself with the incoming heading; the poses after it
    carry the outgoing heading. The window is half of each adjacent link, at most 1 m: a smoothing arc never reaches
    that far (its tangent length is radius / tan(turn / 2): 0.4 m for a 90 deg turn at the 0.4 m radius).
    A turn stop exists so the robot stops on the lane, turns in place and drives straight on (stop_nodes); on the
    smoothed path the pose closest to the node is the arc's middle, so the stop came 0.17 m inside the corner at half
    the turn (135 deg into aisle 0), and the last leg began 45 deg off the aisle 1.4 m before the first bay: c64 amr_2
    drove that diagonal into aisle 0's west rack and stalled (2026-11-20)."""
    def d(p, q):
        return math.hypot(q[0] - p[0], q[1] - p[1])
    wa, wc = min(1.0, 0.5 * d(a, n)), min(1.0, 0.5 * d(n, c))
    i_s = i_e = i_node
    while i_s > 0 and d(pts[i_s - 1], n) < wa:
        i_s -= 1
    while i_e < len(pts) - 1 and d(pts[i_e + 1], n) < wc:
        i_e += 1
    hin, hout = math.atan2(n[1] - a[1], n[0] - a[0]), math.atan2(c[1] - n[1], c[0] - n[0])
    seg = [(n[0] - (wa - s) * math.cos(hin), n[1] - (wa - s) * math.sin(hin), hin)
           for s in (i * step for i in range(int(wa / step))) if wa - s > 1e-6]
    j = len(seg)
    seg.append((n[0], n[1], hin))
    seg += [(n[0] + s * math.cos(hout), n[1] + s * math.sin(hout), hout)
            for s in (i * step for i in range(1, int(wc / step) + 1)) if s < wc - 1e-6]
    return i_s, i_e, seg, j


class Leg:
    def __init__(self, target, dwell_s, drive_status, final_precise=True, station=False, transfer=None):
        self.target, self.dwell_s, self.drive_status, self.precise = target, dwell_s, drive_status, final_precise
        self.station = station           # an arm bay: the transfer ends when the station reports the task served
        self.transfer = transfer         # Transfer kind the robot's own deck performs here (bins), announced on arrival


def _pose2d(t):
    """(x, y, yaw) of a TransformStamped."""
    q = t.transform.rotation
    return (t.transform.translation.x, t.transform.translation.y,
            math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


class SwarmAgent(Node):
    def __init__(self):
        super().__init__('swarm_agent')
        dp = self.declare_parameter
        self.rid = dp('robot_id', 'amr_0').value
        self.graph = LaneGraph(dp('graph', '').value)
        # chargers in service (default: every charger in the graph) and parking spots
        self.chargers = [self.graph.id(c) for c in dp('chargers', ['']).value if c] or self.graph.of_kind('charger')
        self.parking = self.graph.of_kind('parking')
        self.top_up_below = dp('top_up_below', 0.90).value   # a parked robot moves to a free charger below this
        self.speed = dp('nominal_speed', 0.5).value
        self.bid_window = dp('bid_window_s', 1.5).value
        # strict order (2026-11-21): bid only on the first task in task_order this robot can do, waiting for that task's
        # round result or re-offer instead of bidding on later ones (a freed robot bid on every open round and took the one
        # that closed first, so old tasks starved: c65 t0013 open 682 s of 900 s while robots bid eligibly on it and won
        # newer tasks). A task whose round closed more than strict_wait_s ago (the WMS stopped offering it) is skipped.
        # Default on since ADR-049 (2026-11-21): two strict shifts held the offered -> claimed max at 262 / 261 s against
        # 398-682 s without it, at 76/h both times (c68_strict, c69_strict2 vs c65, c67: 72/h); the median wait rose.
        self.strict_order = dp('bid_strict_order', True).value
        self.strict_wait = dp('strict_wait_s', 6.0).value
        self.station_dwell = dp('station_dwell_s', 8.0).value
        self.bin_dwell = dp('bin_dwell_s', 6.0).value
        # arm bays: wait for the station's handshake (False: a fixed station_dwell_s, for runs without station agents)
        self.handshake = dp('station_handshake', True).value
        self.station_giveup = dp('station_giveup_s', 30.0).value   # empty robot: arm out of service this long -> give the task back
        self.station_timeout = dp('station_timeout_s', 3.0).value  # heartbeat older than this = station down
        self.peer_timeout = dp('peer_timeout_s', 3.0).value
        self.lp = LivenessParams(peer_timeout_s=self.peer_timeout, ghost_extra_m=dp('ghost_extra_m', 2.0).value,
                                 reclaim_silent_s=dp('reclaim_silent_s', 20.0).value,
                                 reclaim_stuck_s=dp('reclaim_stuck_s', 120.0).value)
        # lost acknowledgements (wall s): an action goal not accepted in ack_timeout is resent, a route not computed in
        # route_timeout is requested again, a result not received result_poll_s after the robot stopped is re-requested
        self.ack_timeout = dp('ack_timeout_s', 3.0).value
        self.route_timeout = dp('route_timeout_s', 10.0).value
        self.result_poll = dp('result_poll_s', 30.0).value   # > Nav2's 10 s progress-checker abort
        # test hook (fault injection): true = this robot's swarm link is cut, nothing in or out on /swarm/* (its own
        # Nav2 and sensors keep working, as on a real robot whose Wi-Fi drops). `ros2 param set ... link_down true`
        self.link_down = dp('link_down', False).value
        self.add_on_set_parameters_callback(self.on_params)
        # fleet roster (launch passes every robot id): don't act before hearing every peer (DDS discovery can take
        # seconds, and a robot it can't hear is invisible to reservations and charger claims), warn when one goes quiet
        self.fleet = [r for r in dp('fleet', ['']).value if r and r != self.rid]
        self.sync_timeout = dp('sync_timeout_s', 60.0).value
        self.synced, self.t_up, self.missing = not self.fleet, wallclock.monotonic(), None
        self.idle_home_delay = dp('idle_home_delay_s', 3.0).value
        self.idle_park_s = dp('idle_park_s', 20.0).value    # idle off a charger this long: park anyway (don't block a bay)
        # speed zones by lane type, % of the controller's max speed (1.0 m/s): full on streets, slower where
        # people/racks are close (aisles) and where precision matters (docks, queues, chargers)
        dock_pct = dp('zone_dock_pct', 35.0).value
        self.zones = {'street': dp('zone_street_pct', 100.0).value, 'aisle': dp('zone_aisle_pct', 50.0).value,
                      'dock': dock_pct, 'charger': dock_pct, 'park': dock_pct}
        # the lanes along the charger and parking rows (not the last metre into a charger or a spot): the whole fleet
        # files through them at a shift's start; 0 = as the docks
        row_pct = dp('zone_row_pct', 0.0).value or dock_pct
        self.zones.update({'charging': row_pct, 'parking': row_pct})
        self.zone_lookahead = dp('zone_lookahead_m', 1.5).value
        # bins: measure the offset to the bin on the rack's uprights (bin_align.py) and creep onto it before the transfer
        self.bin_align = dp('bin_align', False).value
        self.align_tol = dp('bin_align_tol_m', 0.015).value
        self.align_speed = dp('bin_align_speed', 0.10).value
        self.align_tries = dp('bin_align_tries', 3).value
        self.align_timeout = dp('bin_align_timeout_s', 20.0).value
        self.align_max = dp('bin_align_max_m', 0.35).value       # in total, and at most this far from what the map pose says
        self.rack = Rack(pitch=dp('rack_pitch_m', 1.5).value, post=dp('rack_post_m', 0.10).value,
                         proud=dp('rack_post_proud_m', 0.10).value, half_width=dp('rack_half_aisle_m', 0.9).value)
        self.align_sub, self.scan_mount, self.align_scan = None, None, None
        self.align_req, self.align_handle = Pending(), None
        # loaded motion profile (as payload-carrying AMRs limit speed and turning with a load on the top module): with a
        # carton on the deck at most loaded_pct of full speed, and turn_pct approaching a turn of > 30 deg (the lanes'
        # 0.4 m corner radius at 60 % = 0.6 m/s -> 0.9 m/s^2 lateral). Only with deck_sensor (physical cartons).
        self.loaded_pct = dp('loaded_speed_pct', 80.0).value
        self.turn_pct = dp('loaded_turn_pct', 60.0).value
        self.arrive_tol = dp('arrive_tol_m', 0.3).value
        self.arrive_tol_parking = dp('arrive_tol_parking_m', 0.5).value   # a parked robot needs no precision
        self.deadlock_s = dp('deadlock_after_s', 15.0).value
        self.blocked_reroute_s = dp('reroute_blocked_after_s', 60.0).value
        self.edges_client, self.last_reroute, self.reopen_edge = None, -1e9, None
        self.tp = TrafficParams(horizon_m=dp('horizon_m', 4.0).value, max_nodes=dp('horizon_nodes', 5).value)
        self.cp = ChargeParams(low=dp('battery_low', 0.30).value, resume=dp('battery_resume', 0.60).value,
                               reserve=dp('battery_reserve', 0.12).value, plan_speed=dp('plan_speed', 0.45).value)
        # prior for the measured drain rate: ~0.15 of a charge per working hour (x the sim's battery time scale)
        self.drain = DrainEstimator(dp('drain_prior_per_h', 0.15).value / 3600.0)

        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf, self)
        self.pub_state = self.create_publisher(RobotState, '/swarm/state', STATE_QOS)
        self.pub_bid = self.create_publisher(Bid, '/swarm/bids', EVENT_QOS)
        self.pub_claim = self.create_publisher(Claim, '/swarm/claims', EVENT_QOS)
        self.pub_speed = self.create_publisher(SpeedLimit, 'speed_limit', 10)
        self.pub_transfer = self.create_publisher(Transfer, '/swarm/transfers', EVENT_QOS)
        self.speed_pct, self.speed_sent_at = None, 0.0
        self.create_subscription(RobotState, '/swarm/state', self.on_state, STATE_QOS)
        self.create_subscription(Task, '/swarm/tasks', self.on_task, EVENT_QOS)
        self.create_subscription(Bid, '/swarm/bids', self.on_bid, EVENT_QOS)
        self.create_subscription(Claim, '/swarm/claims', self.on_claim, EVENT_QOS)
        self.create_subscription(StationState, '/swarm/stations', self.on_station, STATE_QOS)
        self.create_subscription(OperatorCommand, '/swarm/operator', self.on_operator, OPERATOR_QOS)
        # arm bays: stop at the staging node one edge short, then dock on the bay's lidar marker (Nav2 docking server)
        # deck load sensors (conveyor top: 0 empty, 1 carton centred, 2 shifted / dangling): never leave a pickup without a
        # centred carton or a drop with one still on, stop at once if the load is lost or shifts on the way
        self.deck_sensor = dp('deck_sensor', False).value
        self.deck_load, self.load_wait_since, self.load_fault = None, None, ''
        self.recenter_since, self.recenter_sent = None, None
        if self.deck_sensor:
            self.create_subscription(UInt8, 'deck/load', lambda m: setattr(self, 'deck_load', m.data), 10)
            self.recenter_cli = self.create_client(Trigger, 'deck/recenter')
        self.dock_bays = dp('dock_bays', False).value
        self.dock_client = ActionClient(self, DockRobot, 'dock_robot')
        self.undock_client = ActionClient(self, UndockRobot, 'undock_robot')
        # Nav2's docking ends on position alone: the agent checks the result against the refined dock pose and docks
        # again from staging if it is off (a 0.27 m staging offset once ended 4 deg off: the cell's dock sensor then
        # refused the arm, fleet run 2026-10-02)
        self.dock_tol = dp('dock_tol_m', 0.012).value
        self.dock_tol_yaw = math.radians(dp('dock_tol_deg', 1.5).value)
        self.staging_tol = dp('staging_tol_m', 0.12).value
        self.dock_pose_msg = None
        self.create_subscription(PoseStamped, 'dock_pose', lambda m: setattr(self, 'dock_pose_msg', m), 10)
        # The docking server's dock_pose is its filtered estimate from the approach, made while moving; the robot stops
        # within 5 mm of it, so judging the dock against it can't see that estimate's own error. With real inputs that
        # error reached 10-14 mm (truth vs reported, chains 50-54, 2026-10-25), and two docks reported at 6 mm stood
        # 16 and 20 mm off: the cell's dock sensor (15 mm) then stopped the arm. Marker detections at standstill agree
        # with the truth to 0.5 mm (spread 0.6 mm, chain 58), so the dock is judged from their mean once settled.
        self.marker_to_dock = dp('marker_to_dock_m', 0.6).value       # the dock database's `to_dock`
        self.det_window = dp('dock_check_window_s', 1.0).value
        self.dets = []                   # (receive time, x, y, yaw) of detected_dock_pose: the marker apex in odom
        self.settle_since = None         # docking: when the robot was first seen still after the server's success
        self.settle_at, self.settle_t0 = None, None              # the place it stands at; when the server reported success
        self.settle_tol = dp('settle_tol_m', 0.003).value
        self.settle_timeout = dp('settle_timeout_s', 10.0).value
        if self.dock_bays:
            self.create_subscription(PoseStamped, 'detected_dock_pose', self.on_detection, 10)
        # docked at a bay, the bay's surveyed pose + the marker-measured dock error is the robot's pose to millimetres;
        # AMCL can be 0.3-0.4 m off there (it stops updating at standstill): the cells' interlock then never saw the
        # robot at its bay and both arms waited all shift (fleet run c41_base, 2026-10-21). AMCL is reset BEFORE the
        # robot reports docked: a reset after it moved the reported pose 0.12 m under a descending arm and the cell
        # faulted ("moved under the arm", c41_base rerun). Beyond relocalize_tol_m: reset, resent every
        # relocalize_every_s up to 3 times; beyond relocalize_max_m the dock is suspect and nothing is reset
        self.reloc_tol = dp('relocalize_tol_m', 0.10).value
        self.reloc_max = dp('relocalize_max_m', 1.0).value
        self.reloc_every = dp('relocalize_every_s', 2.0).value
        # AMCL's heading too (review 2026-11-05 finding 3): the cell's interlock checks it (bay_tol_deg 10); c45_truth
        # had a 37.9 deg AMCL outlier. Reset when AMCL is more than this off the marker-measured heading
        self.reloc_tol_yaw = math.radians(dp('relocalize_tol_deg', 3.0).value)
        self.reloc_at, self.reloc_tries = -1e9, 0
        self.pub_initialpose = self.create_publisher(PoseWithCovarianceStamped, 'initialpose', 10)
        self.dock_state, self.dock_fails, self.docked, self.docking = None, 0, False, False
        # a 905 (FAILED_TO_CONTROL) is the docking controller missing its odom -> base_footprint sample, not a dock gone
        # wrong: every one in the real-input shifts of 2026-10-25 (c51-c55, 49) came with 'Could not get transform' and
        # no collision, and three of them in a row left a robot STUCK at the bay (1-2 robots a shift). They get their
        # own budget per bay visit and do not count towards the 3 attempts; the recovery is the same.
        self.control_fails, self.control_fail_budget = 0, dp('control_fail_budget', 5).value
        # backing out of a bay (to dock again): the docking server's undock reverses to the staging pose; when that is
        # blocked (a person, a robot that isn't an agent) retry every 5 s for up to backout_patience_s, then STUCK
        self.backout_patience = dp('backout_patience_s', 60.0).value
        self.backout_t0, self.backout_why = None, ''
        # from partway out of the bay the rest of the back-out is a straight BackUp to the staging node (backout_plan);
        # the undock only from within undock_from_bay_m of the bay, where its overshoot is that much at most
        self.backup_client = ActionClient(self, BackUp, 'backup')
        self.drive_client = ActionClient(self, DriveOnHeading, 'drive_on_heading')
        self.undock_from_bay = dp('undock_from_bay_m', 0.05).value
        self.backout_speed = dp('backout_speed_mps', 0.15).value
        # leaving an arm bay: a straight BackUp of bay_exit_backup_m along the docking line first, so the ~90 deg turn
        # towards the exit happens off the arm pedestal (chain 41, 2026-10-23: the turn at the bay passes the pedestal
        # by 2-5 cm; MPPI's forward creep in the turn, or the RotationShim handing the turn to MPPI after a late TF
        # sample, wedged 3 robots for the shift). Rule 6 keeps the docking line clear. 0 = turn at the bay as before
        self.bay_exit_backup = dp('bay_exit_backup_m', 0.20).value
        self.route_client = ActionClient(self, ComputeRoute, 'compute_route')
        self.follow_client = ActionClient(self, FollowPath, 'follow_path')
        self.clear_local = self.create_client(ClearEntireCostmap, 'local_costmap/clear_entirely_local_costmap')
        self.create_subscription(BatteryState, 'battery_state', self.on_battery, 10)

        # world knowledge
        self.peers = {}                  # robot_id -> (RobotState, receive wall time); kept when silent (a ghost)
        self.released = {}               # robot_id -> sim stamp of the operator's release (silence before it forgiven)
        self.has_quorum, self.isolated_since, self.ack_waits = True, None, 0
        # operator holds (OperatorCommand PAUSE / OUT_OF_SERVICE, Phase 6): paused = stop at the next held node and take
        # no new work; out of service = take no new work. Fleet-wide pause separate from this robot's own.
        self.paused_fleet, self.paused_me, self.out_of_service = False, False, False
        self.seq, self.first_seq, self.confirmed = 0, {}, set()   # acknowledged reservations (liveness rule 3)
        self.ghost_closed = {}           # edge id -> ghost robot: lanes into a silent robot's nodes, closed for routing
        self.reclaimed = set()           # (task_id, round) given back on a silent claimant's behalf (announce once)
        self.claim_round = {}            # task_id -> auction round of the claim in self.claims
        self.stranded = set()            # (robot, task_id): silent with a box on the deck (logged once)
        self.in_edges = {}               # node -> [(from node, lane id)] of the lanes into it
        for (a, b), eid in self.graph.edge_id.items():
            self.in_edges.setdefault(b, []).append((a, eid))
        self.cut_off_cache, self.trapped_logged = (None, (set(), set())), False
        self.stations = {}               # bay node id -> (StationState, receive wall time)
        self.station_down_since = None
        self.tasks, self.claims, self.done = {}, {}, set()
        self.first_seen = {}             # task_id -> stamp of the first offer heard (a re-offer renews Task.stamp)
        self.bids = {}                   # (task_id, round) -> {robot_id: cost}
        self.decided, self.my_bids = set(), {}
        self.bid_verdict = {}                            # task_id -> 'eligible' | the kind of its ineligibility
        # own state
        self.pose, self.prev_pose, self.speed_est = None, None, 0.0
        # recorded shifts: the transforms are 33 ms old at p99, 100 ms at most (tools/tests/tf_age.py), so 1 s is a fault
        self.pose_stamp = None
        self.pose_age, self.pose_max_age, self.stale_status = 0.0, dp('pose_max_age_s', 1.0).value, None
        self.status, self.battery = RobotState.IDLE, 1.0
        self.bms = False                 # a BMS reports: energy rules active (without one the battery reads 1.0)
        self.charging, self.must_charge, self.charger = False, False, None
        self.battery_rx = None           # when the last valid charge level came in (check_battery)
        self.battery_timeout = dp('battery_timeout_s', 10.0).value
        self.no_charger_logged, self.dock_check_at, self.redocks = False, None, 0
        self.task, self.legs, self.leg = None, [], None
        self.loaded = False              # a box is on the deck (pickup started .. drop done)
        self.noroute_since, self.noroute_parked = None, False
        self.noroute_s = dp('noroute_giveup_s', 30.0).value   # target unreachable this long: give back / wait parked
        self.stuck_since = None
        self.last_node, self.route, self.path, self.node_idx = None, [], None, []
        self.next_idx, self.reserved, self.blocked = 0, [], False
        self.stop_at = set()
        self.wait_s, self.phase = 0.0, 'idle'   # idle | routing | driving | dwelling | bay_exit | retry
        self.retry_at = 0.0
        self.dwell_until, self.idle_since = 0.0, 0.0
        self.follow_handle, self.follow_end, self.follow_state = None, None, None
        self.sent_path = None    # (first, last, n, nearest m, believed pose) of the last FollowPath goal
        self.route_pending, self.bid_pending = False, False
        self.route_req, self.bid_req, self.follow_req = Pending(), Pending(), Pending()
        # the dock and back-out goals: the same lost-ack resend and lost-result re-poll as FollowPath
        self.dock_req, self.backout_req, self.dock_handle, self.backout_handle = Pending(), Pending(), None, None
        self.exitbk_req, self.exitbk_handle = Pending(), None      # the BackUp out of a bay before leaving it
        self.check_unknown_since, self.check_unknown_s = None, 2.0  # dock check without an accuracy figure since
        self.exitbk_from = None          # (map, odom) pose when that BackUp was first sent (cleared on the next arrival)
        self.act_still_since, self.act_polled_at = None, 0.0
        # A controller that keeps failing with nobody near (chain 64, amr_2 jammed 0.44 m off aisle_0's axis with its nose
        # corner against the rack: 60 aborts, 2 give-backs, re-won within 2 s): after recover_after_fails aborts in a
        # row the robot backs recover_backup_m straight out (Nav2 BackUp: its costmap check includes the rear ultrasonics),
        # clears the local costmap and plans the leg again; recover_max such recoveries per leg target, then STUCK.
        # The distance is clamp(projection of the pose on the robot's heading past the node it last left + 0.15 m,
        # recover_backup_m, recover_backup_max_m): 0.5 m is too short to leave a 0.4 m sideways pocket (stuck_B4).
        # A back-up that does not succeed or moves less than recover_blocked_frac of its distance is 'blocked' (stuck_B5r:
        # the side scraped the rack face, friction turned the robot 90 deg, the next BackUp met the rack end at once, error
        # 714, and nothing tried the open floor ahead): the next recovery for that leg target drives forward
        # recover_forward_m (Nav2 DriveOnHeading, collision checks on) instead. recover_max is 3: back, forward, back.
        # test hook: the node the robot counts as having come from at start-up ('' = the nearest one). The chain-64 reproducer
        # spawns on the stuck pose, whose nearest node is the pick node itself, so it would 'arrive' without driving
        self.initial_node = dp('initial_node', '').value
        self.recover_after = dp('recover_after_fails', 4).value
        self.recover_backup = dp('recover_backup_m', 0.5).value       # 0 = off
        self.recover_backup_max = dp('recover_backup_max_m', 2.0).value
        self.recover_max = dp('recover_max', 3).value
        self.recover_clear = dp('recover_clear_m', 2.5).value         # no robot closer than this (map frame)
        self.recover_forward = dp('recover_forward_m', 0.4).value
        self.recover_blocked_frac = 0.5
        # A straight back-up (or forward drive) that turns the chassis is pivoting about a contact (B5r3/B5r4/B5r5: corner
        # caught on a rack upright, +89 -> +4 deg while backing, and AMCL walked 3-4 m off meanwhile): beyond
        # recover_pivot_deg of odometry yaw the recovery is cancelled and counts as blocked (the next one drives forward).
        self.recover_pivot = math.radians(dp('recover_pivot_deg', 20.0).value)    # 0 = off
        self.recov_yaw0 = None
        # Localization watch (stall reproducer B5r3, 2026-11-21): backing out of the stall pinned on a rack upright, the
        # robot pivoted 85 deg and AMCL walked its estimate 4 m away in 20 s (recovery_alpha 0: it never came back); every
        # path was then rejected as 'Resulting plan has 0 poses in it' and the recoveries ran blind on the wrong pose.
        # An AMCL correction at the robot's position above loc_jump_m within loc_window_s means the pose is lost: stop,
        # give an empty-deck task back, report STUCK and drive nothing until an initialpose (an operator relocalizing,
        # or the agent's own bay relocalization) arrives. 0 = off.
        self.loc_watch = LocWatch(dp('loc_window_s', 20.0).value, dp('loc_jump_m', 1.0).value)
        self.loc_lost, self.loc_holdoff_until = None, 0.0
        # Scope (c71_real, 2026-12-11): with wheel odometry a correct AMCL correction reached 1.00 m in normal driving
        # (amr_3's corrected pose was its truth within 2 cm) and the robot stood STUCK for the rest of the shift. B5r3's
        # lost pose happened during a recovery pinned on a rack (wheels slipping against a contact), so by default the
        # watch stops the robot only during a recovery and loc_window_s after it ('recovery'); elsewhere a correction
        # beyond loc_jump_m is logged and the pose kept. 'always' = the old behaviour.
        self.loc_scope = dp('loc_watch_scope', 'recovery').value
        self.loc_scope_until = 0.0
        self.create_subscription(PoseWithCovarianceStamped, 'initialpose', self.on_initialpose, 10)
        self.recoveries, self.recov_t0 = {}, None                    # leg target node -> recoveries used
        self.recov_blocked = {}                                      # leg target node -> its last recovery was blocked
        self.recov_dist, self.recov_forward_on, self.recov_ok = 0.0, False, False
        self.recov_req, self.recov_handle, self.recov_from = Pending(), None, None
        # A task given back for no progress is not bid on again for giveback_cooldown_s (sim s), and no task at all until
        # the robot has moved giveback_min_move_m (map/odom) or recovered: the cheapest bidder for a task is the robot
        # standing next to it, which is the robot that cannot reach it (chain 64: t0004 re-won within 2 s, twice)
        self.giveback_cooldown = dp('giveback_cooldown_s', 300.0).value
        self.giveback_min_move = dp('giveback_min_move_m', 0.3).value
        self.gave_back, self.moved_gate = {}, None                   # task_id -> sim s; (map, odom) pose at the give-back
        # lanes closed in my route server: what I want (ghosts' lanes + a deadlock re-route's lane) vs what it confirmed;
        # sync_edges() sends the difference, again after ack_timeout if no answer came (a lost request used to leave a
        # ghost's lanes open for good while the agent believed them closed)
        self.edges_acked, self.edges_inflight, self.edges_req = set(), None, Pending()
        self.result_polled_at, self.still_since = 0.0, None
        self.leg_fail = 0
        self.create_timer(0.2, self.tick)
        self.get_logger().info(f'{self.rid}: swarm agent up, {len(self.chargers)} chargers, '
                               f'{len(self.graph.pos)} lane-graph nodes')

    # ------------------------------------------------------------------ inputs
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_params(self, params):
        for prm in params:
            if prm.name == 'link_down':
                self.link_down = bool(prm.value)
                self.get_logger().warn(f'{self.rid}: TEST swarm link {"CUT" if self.link_down else "restored"}')
        return SetParametersResult(successful=True)

    def on_state(self, m):
        if self.link_down or m.robot_id == self.rid:
            return
        prev = self.peers.get(m.robot_id)
        if prev is not None and wallclock.monotonic() - prev[1] >= self.peer_timeout:
            self.get_logger().info(f'{self.rid}: hears {m.robot_id} again after '
                                   f'{wallclock.monotonic() - prev[1]:.0f} s')
        if m.robot_id in self.released and stamp_s(m.stamp) > self.released[m.robot_id]:
            del self.released[m.robot_id]
            self.get_logger().warn(f'{self.rid}: released robot {m.robot_id} is back in the fleet')
        self.peers[m.robot_id] = (m, wallclock.monotonic())
        # two robots on one task (bids or claims lost, e.g. while DDS discovery is still settling, or a re-auction the
        # original claimant never heard): the heartbeat is state, so this repairs itself even when the claim events
        # never arrive — a box on the deck wins, then the newer auction round, then the lower id (liveness.outranks)
        if self.task is not None and m.task_id == self.task.task_id and \
                outranks((m.loaded, m.task_round, m.robot_id), (self.loaded, self.task.round, self.rid)):
            self.get_logger().warn(f'{self.rid}: {m.robot_id} is also doing {m.task_id} (round {m.task_round}) and '
                                   f'outranks me (round {self.task.round}); dropping it')
            self.claims[m.task_id], self.claim_round[m.task_id] = m.robot_id, m.task_round
            self.abort_task()

    def on_task(self, m):
        if self.link_down:
            return
        if m.task_id in self.done and not (self.task is not None and self.task.task_id == m.task_id):
            return                                        # a late or repeated offer of a finished task
        cur = self.tasks.get(m.task_id)
        if cur is None or m.round >= cur.round:
            self.tasks[m.task_id] = m
        self.first_seen.setdefault(m.task_id, stamp_s(m.stamp))
        skew = self.now() - stamp_s(m.stamp)              # bids close bid_window after the stamp, on my clock
        if abs(skew) > self.bid_window:
            self.get_logger().error(f'{self.rid}: the offer of {m.task_id} is stamped {skew:+.1f} s from my clock: the '
                                    f'WMS and robot clocks differ (NTP?) or the network is slow; bids will be missed',
                                    throttle_duration_sec=30.0)
        # offered again well after the claim I know, and nobody I hear is on it: its RELEASE never reached me. (Not on
        # the very next round: that offer can cross the CLAIM, before the winner's heartbeat shows the task.)
        if m.task_id in self.claims and m.round > self.claim_round.get(m.task_id, 0) + 1 and \
                (self.task is None or self.task.task_id != m.task_id) and \
                not any(s.task_id == m.task_id for s, _ in self.peers.values()):
            del self.claims[m.task_id]
        # the WMS re-targets my box to another bin (its bin was cut off): drive there instead
        if self.task is not None and m.task_id == self.task.task_id and m.dest_id and m.dest_id != self.task.dest_id \
                and self.loaded:
            self.get_logger().warn(f'{self.rid}: WMS re-targets {m.task_id} to {m.dest_id} (was {self.task.dest_id})')
            self.task = m
            new = self.graph.id(m.dest_id)
            for leg in ([self.leg] if self.leg is not None else []) + self.legs:
                if leg.drive_status == RobotState.TO_DROP and not leg.station:
                    leg.target = new
            if self.phase == 'aligning':                 # at the old bin, nothing handed over yet
                self.stop_align_move()
                self.listen_scan(False)
                self.phase = 'retry'
            if self.phase in ('driving', 'retry') and self.leg is not None and self.leg.target == new:
                if self.phase == 'driving' and self.next_idx > 0:
                    self.replan('drop re-targeted')
                else:
                    self.stop_following()
                    self.legs.insert(0, self.leg); self.leg = None
                    self.phase, self.retry_at = 'retry', self.now()

    def on_bid(self, m):
        if self.link_down or m.task_id in self.done:
            return
        self.bids.setdefault((m.task_id, m.round), {})[m.robot_id] = m.cost

    def on_claim(self, m):
        if self.link_down or m.resource_type != Claim.TASK:
            return
        tid = m.resource_id
        if m.action == Claim.CLAIM:
            prev = self.claims.get(tid)
            if prev is None or outranks((False, m.round, m.robot_id), (False, self.claim_round.get(tid, 0), prev)):
                self.claims[tid], self.claim_round[tid] = m.robot_id, m.round
            # conflicting claim (message loss): the same rule decides; the loser drops the task
            if self.task and self.task.task_id == tid and m.robot_id != self.rid and not self.loaded and \
                    outranks((False, m.round, m.robot_id), (False, self.task.round, self.rid)):
                self.get_logger().warn(f'{self.rid}: {m.robot_id} also claimed {tid} and outranks me; dropping it')
                self.abort_task()
        elif m.action in (Claim.DONE, Claim.CANCEL):
            self.done.add(tid)
            if m.action == Claim.CANCEL and self.task is not None and self.task.task_id == tid and not self.loaded:
                self.get_logger().warn(f'{self.rid}: the WMS withdrew {tid}; dropping it')
                self.claims.pop(tid, None)
                self.abort_task()
        elif m.action == Claim.RELEASE:
            if m.by and m.by != m.robot_id:
                self.reclaimed.add((tid, m.round))
            if self.claims.get(tid) == m.robot_id:
                del self.claims[tid]              # given back: open again when the WMS re-offers it
            # my own task, given back on my behalf while my peers couldn't hear me: it's being re-auctioned
            if m.robot_id == self.rid and m.by and m.by != self.rid and self.task is not None and \
                    self.task.task_id == tid and self.task.round == m.round:
                if self.loaded:
                    self.get_logger().error(f'{self.rid}: {m.by} gave my {tid} back while the box is on my deck; '
                                            f'delivering it anyway')
                else:
                    self.get_logger().warn(f'{self.rid}: {m.by} gave {tid} back on my behalf (I was silent); dropping it')
                    self.abort_task()

    def on_operator(self, m):
        if self.link_down:
            return
        if m.command == OperatorCommand.ACK_FAULT and m.target == self.rid:
            if self.dock_state == 'gave_up':
                self.get_logger().warn(f'{self.rid}: operator {m.issued_by or "?"} acknowledged the docking fault: '
                                       f'back to staging, fresh attempts')
                self.dock_fails = self.control_fails = 0
                self.status = self.leg.drive_status if self.leg is not None else RobotState.IDLE
                if self.in_bay():          # nose-in at the pedestal: a forward-only path can't leave (deadlock, 2026-10-03)
                    self.back_out(self.graph.name[self.route[-1]], 'operator acknowledged')
                else:
                    self.restage()
            elif self.status == RobotState.STUCK and self.phase == 'driving' and self.leg is not None:
                self.get_logger().warn(f'{self.rid}: operator {m.issued_by or "?"} acknowledged the stuck controller: '
                                       f'fresh recoveries')
                self.recoveries.pop(self.leg.target, None); self.recov_blocked.pop(self.leg.target, None)
                self.leg_fail, self.status = 4, self.leg.drive_status
                self.follow_state = GoalStatus.STATUS_ABORTED    # drive() starts the recovery at once
            elif self.phase == 'dwelling' and self.docked and self.dock_bays and self.leg is not None and \
                    self.leg.station and self.handshake and self.station_down(self.leg.target):
                self.redock_for_operator(m)
            else:
                self.get_logger().info(f'{self.rid}: operator acknowledged a fault; nothing to retry')
            return
        if m.command in (OperatorCommand.PAUSE, OperatorCommand.RESUME, OperatorCommand.OUT_OF_SERVICE,
                         OperatorCommand.IN_SERVICE):
            self.operator_hold(m)
            return
        if m.command == OperatorCommand.RELEASE_ROBOT and m.target != self.rid:
            self.released[m.target] = stamp_s(m.stamp)
            self.get_logger().warn(f'{self.rid}: operator {m.issued_by or "?"} released {m.target}'
                                   f'{": " + m.reason if m.reason else ""} — its lanes and charger are free, '
                                   f'it no longer counts for quorum')

    def redock_for_operator(self, m):
        """ACK_FAULT for a robot docked at an arm bay whose arm is out of service (a safeguard stop that only clears when
        the robot is somewhere else, c75_real 2026-12-12: docked 15.3 mm off, the arm held in the bay volume, the cell
        STOPPED for the rest of the shift): as a person sends it away — back out of the bay and dock again from the
        staging pose, the same path as an inaccurate dock. The robot waits empty for its carton (the station marked it
        loaded when the arm started): the flag is cleared unless the deck sensor does read a carton, so its task can
        be given back as for any empty robot at an arm that stays out of service."""
        name = self.graph.name[self.route[-1]]
        self.get_logger().warn(f'{self.rid}: operator {m.issued_by or "?"} sent me away from {name} (its arm is out of '
                               f'service): backing out to dock again')
        self.docked, self.dock_fails, self.control_fails = False, 0, 0
        if self.leg.drive_status == RobotState.TO_PICK and not self.deck_load:
            self.loaded = False
        self.phase, self.status = 'driving', self.leg.drive_status
        self.next_idx, self.last_node = len(self.route) - 1, self.route[-2]     # as while docking
        self.back_out(name, 'operator sent it away')

    def operator_hold(self, m):
        """PAUSE / RESUME (target '' = whole fleet) and OUT_OF_SERVICE / IN_SERVICE (this robot only)."""
        mine, fleet = m.target == self.rid, m.target in ('', '*')
        if not (mine or fleet):
            return
        before = (self.paused(), self.out_of_service)
        if m.command == OperatorCommand.PAUSE:
            if fleet:
                self.paused_fleet = True
            else:
                self.paused_me = True
        elif m.command == OperatorCommand.RESUME:
            if fleet:
                self.paused_fleet = self.paused_me = False
            else:
                self.paused_me = False
        elif mine and m.command == OperatorCommand.OUT_OF_SERVICE:
            self.out_of_service = True
        elif mine and m.command == OperatorCommand.IN_SERVICE:
            self.out_of_service = False
        if (self.paused(), self.out_of_service) != before:
            self.get_logger().warn(f'{self.rid}: operator {m.issued_by or "?"}: '
                                   f'{"paused" if self.paused() else "running"}, '
                                   f'{"out of service" if self.out_of_service else "in service"}'
                                   f'{": " + m.reason if m.reason else ""}')

    def paused(self):
        return self.paused_fleet or self.paused_me

    def on_station(self, m):
        if self.link_down:
            return
        if m.bay_node in self.graph.by_name:
            self.stations[self.graph.by_name[m.bay_node]] = (m, wallclock.monotonic())

    def station_state(self, bay):
        """Latest heartbeat of the station serving `bay`, None if unheard or stale."""
        m = self.stations.get(bay)
        return m[0] if m and wallclock.monotonic() - m[1] < self.station_timeout else None

    def station_down(self, bay):
        st = self.station_state(bay)
        return st is None or st.state == StationState.FAULT

    def on_battery(self, m):
        soc = float(m.percentage)
        if not 0.0 <= soc <= 1.0:        # NaN = not measured (sensor_msgs/BatteryState); compared with NaN no rule fires
            if self.battery_rx is None:
                self.battery_rx = self.now()        # a BMS is there: check_battery's time-out runs from here
            self.bms = True
            self.get_logger().warn(f'{self.rid}: battery reports no charge level ({m.percentage})',
                                   throttle_duration_sec=30.0)
            return
        self.bms, self.battery, self.battery_rx = True, soc, self.now()
        self.charging = m.power_supply_status in (BatteryState.POWER_SUPPLY_STATUS_CHARGING,
                                                  BatteryState.POWER_SUPPLY_STATUS_FULL)
        self.drain.update(self.now(), self.battery, working=self.task is not None and not self.charging)
        if self.battery < self.cp.low and not self.must_charge:
            self.must_charge = True
            self.get_logger().info(f'{self.rid}: battery {100 * self.battery:.0f} % < {100 * self.cp.low:.0f} %: '
                                   f'no new work, charging after the current task')
        elif self.must_charge and self.battery >= self.cp.resume:
            self.must_charge = False
            self.get_logger().info(f'{self.rid}: battery {100 * self.battery:.0f} %: back to work')

    def check_battery(self):
        """A BMS that stops reporting a charge level: the last one says less every minute, so no new work and to a charger
        (the first valid level at or above the resume threshold puts the robot back to work)."""
        if self.bms and not self.must_charge and self.now() - self.battery_rx > self.battery_timeout:
            self.must_charge = True
            self.get_logger().error(f'{self.rid}: no valid battery level for {self.battery_timeout:.0f} s '
                                    f'(last {100 * self.battery:.0f} %): no new work, going to a charger')

    def check_peers(self):
        """Roster check. False while still waiting for the first contact with every peer (max sync_timeout_s)."""
        if not self.fleet:
            return True
        t = wallclock.monotonic()
        missing = [r for r in self.fleet if r not in self.peers or t - self.peers[r][1] >= self.peer_timeout]
        if missing != self.missing:
            if missing:
                self.get_logger().warn(f'{self.rid}: can\'t hear {missing} '
                                       f'({"waiting before acting" if not self.synced else "held where last heard"})')
            elif self.missing is not None:
                self.get_logger().info(f'{self.rid}: hears all {len(self.fleet)} peers'
                                       f'{f" after {t - self.t_up:.0f} s" if not self.synced else ""}')
            self.missing = missing
        if not self.synced and (not missing or t - self.t_up > self.sync_timeout):
            self.synced = True
            self.idle_since = self.now()
        return self.synced

    def heard(self):
        t = wallclock.monotonic()
        return [r for r, (_, rx) in self.peers.items() if t - rx < self.peer_timeout]

    def ghosts(self):
        """Silent peers not released by an operator: robot_id -> (last RobotState, silent for s, nodes held)."""
        t, out = wallclock.monotonic(), {}
        for rid, (s, rx) in self.peers.items():
            if t - rx < self.peer_timeout:
                continue
            if rid in self.released and self.released[rid] >= stamp_s(s.stamp):
                continue
            out[rid] = (s, t - rx, ghost_hold(self.graph, list(s.reserved_nodes), list(s.route), s.pose.x, s.pose.y,
                                               self.lp.ghost_extra_m))
        return out

    def cut_off(self, ghosts=None):
        """(nodes silent robots hold, nodes cut off by them): on one-way lanes a stopped robot can leave a stretch with
        no way out (trapped) or no way in; nobody is sent there (liveness rule 1, LaneGraph.cut_off)."""
        ghosts = self.ghosts() if ghosts is None else ghosts
        held = frozenset(n for _, _, h in ghosts.values() for n in h)
        if self.cut_off_cache[0] != held:
            self.cut_off_cache = (held, (set(held), self.graph.cut_off(held), self.graph.trapped(held)))
        return self.cut_off_cache[1][:2]

    def trapped_nodes(self):
        self.cut_off()
        return self.cut_off_cache[1][2]

    def confirm(self):
        """Liveness rule 3: reserved nodes every peer I hear has acknowledged. Returns the confirmed set."""
        t = wallclock.monotonic()
        live = [s for s, rx in self.peers.values() if t - rx < self.peer_timeout]
        self.confirmed &= set(self.reserved)
        for n in self.reserved:
            if n not in self.confirmed and acked(self.first_seq.get(n), self.rid, live):
                self.confirmed.add(n)
        return self.confirmed

    def live_peers(self):
        """Traffic view: peers heard recently, plus silent ones frozen where they were last heard (a ghost holds its
        reservations and never ages)."""
        t = wallclock.monotonic()
        out = [Peer(s.robot_id, s.pose.x, s.pose.y, list(s.reserved_nodes), s.wait_s)
               for s, rx in self.peers.values() if t - rx < self.peer_timeout]
        out += [Peer(rid, s.pose.x, s.pose.y, held, 0.0) for rid, (s, _, held) in self.ghosts().items()]
        return out

    def check_quorum(self):
        """Liveness rule 2. Logs transitions; while isolated the robot takes no new work and stops at its next node."""
        q = quorum(self.rid, self.heard(), self.fleet, self.released) if self.fleet else True
        if q != self.has_quorum:
            now = self.now()
            if q:
                self.get_logger().warn(f'{self.rid}: hears a quorum of the fleet again after '
                                       f'{now - self.isolated_since:.0f} s isolated; resuming')
                self.isolated_since = None
            else:
                self.isolated_since = now
                self.get_logger().error(f'{self.rid}: ISOLATED — hears only {sorted(self.heard())} of {self.fleet}; '
                                        f'stopping at my next held node')
            self.has_quorum = q
        return q

    def send(self, pub, msg):
        if not self.link_down:
            pub.publish(msg)

    # ------------------------------------------------------------------ main loop
    def tick(self):
        if not self.update_pose():
            return
        if self.hold_stale_pose():
            self.publish_state()           # still heard by the fleet: silence would get its task re-auctioned
            return
        if self.last_node is None:
            self.last_node = self.graph.id(self.initial_node) if self.initial_node else self.graph.nearest(*self.pose[:2])
            self.reserved = [self.last_node]
            self.idle_since = self.now()
        if not self.check_peers():
            self.publish_state()           # heartbeat only until every peer is heard
            return
        if self.loc_lost is not None:      # no bids, no driving, no energy moves on a lost pose
            self.status = RobotState.STUCK
            self.publish_state()
            return
        self.check_quorum()
        self.check_battery()
        self.check_requests()
        if self.has_quorum:                # isolated: no new work, no re-auctions, no energy moves (liveness rule 2)
            self.auction()
            self.check_station()
            self.reclaim_for_silent()
            self.update_ghost_edges()
            self.check_stuck()
            self.check_noroute()
        self.watch_load()
        if self.phase == 'driving':
            self.drive()
        elif self.phase == 'dwelling':
            self.dwell()
        elif self.phase == 'aligning':
            self.align()
        elif self.phase == 'retry' and self.now() >= self.retry_at:
            self.next_leg(first=True)
        elif self.phase == 'recovering':
            self.watch_recovery()
        elif self.phase == 'bay_leave':                  # backing out of a bay after its task was dropped
            if self.dock_state == 'backout_wait' and self.now() >= self.dock_retry_at and not self.paused():
                self.back_out(self.graph.name[self.route[-1]], self.backout_why)
        elif self.phase == 'idle':
            self.reserved = [self.last_node]
            if self.has_quorum and not self.paused():
                self.idle_energy()
        self.energy_status()
        self.publish_state()

    def check_requests(self):
        """Action requests whose answer never came (a response dropped by DDS under load: seen as 'Failed to send goal
        response (timeout)' in Nav2 at fleet scale): ask again. Late answers to abandoned requests are ignored (tokens)."""
        t = wallclock.monotonic()
        if self.phase == 'routing' and self.route_req.overdue(t, self.route_timeout):
            self.get_logger().warn(f'{self.rid}: no answer from the route server in {self.route_timeout:.0f} s; asking again')
            self.route_req.clear()
            self.legs.insert(0, self.leg); self.leg = None
            self.phase, self.retry_at = 'retry', self.now()
        if self.bid_pending and self.bid_req.overdue(t, self.ack_timeout):
            self.bid_req.clear(); self.bid_pending = False     # the bid window has passed anyway
        if self.follow_req.overdue(t, self.ack_timeout):
            self.get_logger().warn(f'{self.rid}: FollowPath goal not acknowledged in {self.ack_timeout:.0f} s; resending')
            self.follow_req.clear()
            self.follow_end, self.follow_state = None, None    # drive() sends it again
        # result lost: goal accepted, robot standing still, no result for result_poll_s -> request the result again
        if self.follow_handle is not None and self.follow_state == GoalStatus.STATUS_EXECUTING and self.speed_est < 0.02:
            self.still_since = self.still_since or t
            if t - self.still_since > self.result_poll and t - self.result_polled_at > self.result_poll:
                self.result_polled_at = t
                self.get_logger().info(f'{self.rid}: no FollowPath result after {t - self.still_since:.0f} s standing '
                                       f'still; requesting it again')
                h = self.follow_handle
                h.get_result_async().add_done_callback(lambda r, h=h: self.on_follow_done(h, r))
        else:
            self.still_since = None
        if self.phase == 'recovering' and (self.recov_req.overdue(t, self.ack_timeout) or (
                self.recov_t0 is not None and self.now() - self.recov_t0 > self.recov_dist / self.backout_speed + 25.0)):
            self.recovery_done('back-up goal or result lost')
        # DockRobot / UndockRobot / BackUp: the same two losses (chain 38: a lost answer would hold the bay for the shift)
        bay = self.graph.name[self.route[-1]] if self.route else ''
        if self.dock_req.overdue(t, self.ack_timeout):
            self.get_logger().warn(f'{self.rid}: DockRobot goal not acknowledged in {self.ack_timeout:.0f} s; resending')
            self.dock_req.clear()
            self.dock_state = None                             # drive() -> start_dock() sends it again
        if self.backout_req.overdue(t, self.ack_timeout):
            self.get_logger().warn(f'{self.rid}: back-out goal not acknowledged in {self.ack_timeout:.0f} s; resending')
            self.backout_req.clear()
            self.back_out(bay, self.backout_why)
        if self.exitbk_req.overdue(t, self.ack_timeout) and self.phase == 'bay_exit':
            self.get_logger().warn(f'{self.rid}: bay-exit BackUp goal not acknowledged in {self.ack_timeout:.0f} s; '
                                   f'resending')
            self.exitbk_req.clear()
            self.leave_bay(retry=True)
        h = self.dock_handle or self.backout_handle or self.exitbk_handle
        if h is not None and self.speed_est < 0.02:
            self.act_still_since = self.act_still_since or t
            if t - self.act_still_since > self.result_poll and t - self.act_polled_at > self.result_poll:
                self.act_polled_at = t
                what = 'DockRobot' if h is self.dock_handle else 'back-out' if h is self.backout_handle else 'bay-exit'
                self.get_logger().info(f'{self.rid}: no {what} result after {t - self.act_still_since:.0f} s standing '
                                       f'still; requesting it again')
                done = self.on_dock_done if h is self.dock_handle else self.on_undock_done if h is self.backout_handle \
                    else lambda r, _bay, h: self.on_exitbk_done(r, h)
                h.get_result_async().add_done_callback(lambda r, h=h, done=done: done(r, bay, h))
        else:
            self.act_still_since = None
        self.sync_edges()                                      # a lost lane request is sent again

    def edges(self):
        """This robot's route_server adjust_edges client (None until the service is found)."""
        if self.edges_client is None:
            ns = self.get_namespace().rstrip('/')
            names = [n for n, _ in self.get_service_names_and_types() if n.startswith(ns + '/') and n.endswith('adjust_edges')]
            if names:
                self.edges_client = self.create_client(DynamicEdges, names[0])
        return self.edges_client

    def wanted_edges(self):
        return set(self.ghost_closed) | ({self.reopen_edge} if self.reopen_edge is not None else set())

    def sync_edges(self):
        """Bring the route server's closed lanes to wanted_edges(): send the difference now if the wish changed, else
        again once the last request has gone unanswered for ack_timeout."""
        want, t = self.wanted_edges(), wallclock.monotonic()
        if want == self.edges_acked or self.edges() is None:
            return
        if want == self.edges_inflight and not self.edges_req.overdue(t, self.ack_timeout):
            return
        tok = self.edges_req.send(t)
        self.edges_inflight = want
        self.edges_client.call_async(DynamicEdges.Request(closed_edges=sorted(want - self.edges_acked),
                                                          opened_edges=sorted(self.edges_acked - want))
                                     ).add_done_callback(lambda f, tok=tok, want=want: self.on_edges(f, tok, want))

    def on_edges(self, f, tok, want):
        if self.edges_req.ack(tok) and f.result() is not None and f.result().success:
            self.edges_acked, self.edges_inflight = want, None

    def update_ghost_edges(self):
        """Routing avoids silent robots: the lanes into the nodes a ghost holds are closed in this robot's route
        server (reopened when it's heard again or released). A route already passing one is planned again."""
        ghosts = self.ghosts()
        held, cut = self.cut_off(ghosts)
        # lanes into a ghost's nodes, and the entrances of what it cuts off (lanes inside stay open so a robot caught
        # in there can still finish what it can)
        want = {eid: 1 for n in held for _, eid in self.in_edges.get(n, ())}
        want.update({eid: 1 for n in cut for a, eid in self.in_edges.get(n, ()) if a not in cut})
        trapped = self.trapped_nodes()
        if self.last_node in trapped and not self.trapped_logged:
            self.trapped_logged = True
            self.get_logger().error(f'{self.rid}: TRAPPED at {self.graph.name[self.last_node]}: every way out passes '
                                    f'silent {sorted(ghosts)} — waiting for an operator')
        elif self.last_node not in trapped:
            self.trapped_logged = False
        if want.keys() == self.ghost_closed.keys() or self.edges() is None:
            return
        closed = sorted(set(want) - set(self.ghost_closed))
        opened = sorted(set(self.ghost_closed) - set(want))
        self.ghost_closed = want
        self.sync_edges()
        self.get_logger().info(f'{self.rid}: routing around silent {sorted(ghosts) or "nobody"} '
                               f'({len(closed)} lanes closed, {len(opened)} reopened, {len(cut)} nodes cut off)')
        blocked = held | cut
        if opened and self.noroute_parked and self.loaded:
            self.drop_park_detour(f'{len(opened)} lanes reopened')
        if closed and self.phase == 'driving' and self.leg is not None and self.next_idx > 0 and \
                blocked & set(self.route[self.next_idx:]) and self.route[self.next_idx] not in self.reserved:
            self.replan(f'my route passes silent {sorted(ghosts)}')

    def drop_park_detour(self, why):
        """check_noroute sent this loaded robot to a parking spot because its target was unreachable; lanes have
        reopened (the silent robot was heard again or released by an operator): drop the detour, go on to the target.
        c88_dir (2026-12-14): two loaded robots kept driving to park_5 after the release, deadlocked there, and the
        outbound bay starved for the rest of the shift."""
        self.noroute_parked = False
        if self.leg is None and len(self.legs) > 1 and self.legs[0].target in self.parking:
            self.legs.pop(0)                             # the detour not planned yet ('retry')
            self.phase, self.retry_at = 'retry', self.now()
        elif self.leg is not None and self.leg.target in self.parking and self.legs and self.phase == 'routing':
            self.route_req.clear()                       # its route answer is ignored when it comes
            self.leg, self.route_pending = None, False
            self.phase, self.retry_at = 'retry', self.now()
        elif self.leg is not None and self.leg.target in self.parking and self.legs and self.phase == 'driving':
            self.stop_following()
            if self.next_idx > 0:
                self.last_node = self.route[self.next_idx - 1]
            self.leg, self.phase = None, 'rerouting'
        else:
            return                                       # at the spot already: its retry of the target goes on
        self.noroute_since = None
        self.get_logger().warn(f'{self.rid}: {why}; dropping the parking detour, on to '
                               f'{self.graph.name[self.legs[0].target]}')
        if self.phase == 'rerouting':
            self.next_leg(first=True)

    def replan(self, why):
        """Plan the current leg again from the node just passed (the route server has changed lanes)."""
        self.get_logger().warn(f'{self.rid}: {why}; re-planning to {self.graph.name[self.leg.target]}')
        self.stop_following()
        self.legs.insert(0, self.leg)
        self.last_node, self.phase = self.route[self.next_idx - 1], 'rerouting'
        self.next_leg(first=True)

    def reclaim_for_silent(self):
        """Liveness rule 4: the task of a claimant silent for reclaim_silent_s (or released by an operator) is given
        back on its behalf by the lowest-id robot I can hear (myself included) — once per task round."""
        t = wallclock.monotonic()
        for rid, (s, rx) in self.peers.items():
            if t - rx < self.peer_timeout or not s.task_id or s.task_id in self.done:
                continue
            released = rid in self.released and self.released[rid] >= stamp_s(s.stamp)
            if s.loaded and (rid, s.task_id) not in self.stranded:
                self.stranded.add((rid, s.task_id))
                self.get_logger().error(f'{self.rid}: {rid} went silent with a box on its deck ({s.task_id}); '
                                        f'its task stays with it — a person has to recover the box')
            key = (s.task_id, s.task_round)
            if key in self.reclaimed or self.claims.get(s.task_id) not in (None, rid) or \
                    not reclaimable(t - rx, released, s.task_id, s.loaded, self.lp):
                continue
            if announcer(self.rid, self.heard()) != self.rid:
                continue
            self.reclaimed.add(key)
            self.claims.pop(s.task_id, None)
            self.get_logger().warn(f'{self.rid}: {rid} silent for {t - rx:.0f} s{" (released)" if released else ""}: '
                                   f'giving its task {s.task_id} back for re-auction')
            self.send(self.pub_claim, Claim(stamp=self.get_clock().now().to_msg(), resource_type=Claim.TASK,
                                            resource_id=s.task_id, robot_id=rid, action=Claim.RELEASE,
                                            round=s.task_round, by=self.rid))

    def check_noroute(self):
        """The leg's target has been unreachable for noroute_s (a silent robot cut it off): don't wait in the lane.
        Empty: give the task back (or drop the trip to a charger / parking spot). Loaded: wait on a parking spot and
        try again from there (the WMS may re-target the box to another bin meanwhile)."""
        if self.phase != 'retry' or self.noroute_since is None or self.now() - self.noroute_since < self.noroute_s:
            return
        target = self.legs[0].target if self.legs else None
        self.noroute_since = None
        if self.task is None:
            self.get_logger().warn(f'{self.rid}: {self.graph.name.get(target, target)} unreachable; choosing another spot')
            self.legs, self.leg = [], None
            self.phase, self.status, self.idle_since = 'idle', RobotState.IDLE, self.now() - self.idle_park_s
        elif not self.loaded:
            self.give_back(f'{self.graph.name.get(target, target)} unreachable for {self.noroute_s:.0f} s')
        elif not self.noroute_parked and self.last_node not in self.parking:
            spot = self.pick(self.last_node, self.parking)
            if spot is not None:
                self.noroute_parked = True
                self.get_logger().warn(f'{self.rid}: loaded, {self.graph.name.get(target, target)} unreachable; waiting at '
                                       f'{self.graph.name[spot]} out of the lanes')
                self.legs.insert(0, Leg(spot, 0.0, self.legs[0].drive_status if self.legs else RobotState.TO_DROP,
                                        final_precise=False))
                self.next_leg(first=True)

    def check_stuck(self):
        """Liveness rule 4: an empty robot that can't make progress for reclaim_stuck_s (controller failing, battery
        empty, blocked, or no route) gives its task back so another robot can do it."""
        stuck = self.status == RobotState.STUCK or self.wait_s > 0.0 or self.phase in ('retry', 'recovering') or self.paused()
        if self.task is None or self.loaded or not stuck:
            self.stuck_since = None
            return
        now = self.now()
        self.stuck_since = self.stuck_since or now
        if now - self.stuck_since > self.lp.reclaim_stuck_s:
            self.give_back(f'no progress for {now - self.stuck_since:.0f} s', stuck=True)

    def update_pose(self):
        try:
            t = self.tf.lookup_transform('map', 'base_footprint', Time())
        except Exception:
            return False
        stamp = stamp_s(t.header.stamp)
        self.pose_age = self.now() - stamp if stamp > 0.0 else 0.0       # 0: a static or unstamped transform
        if self.pose_age > self.pose_max_age:
            return self.pose is not None         # the old pose stays; its "no motion" must not read as a standstill
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x, y = t.transform.translation.x, t.transform.translation.y
        fresh, self.pose_stamp = stamp <= 0.0 or stamp != self.pose_stamp, stamp
        if self.pose is not None and fresh:          # the same transform again says nothing about the speed
            step = math.hypot(x - self.pose[0], y - self.pose[1])
            # not a millimetre since the last tick = stopped, now (the filtered estimate took ~0.6 s to fall below the
            # cells' 0.02 m/s interlock threshold after every dock, fleet run 2026-10-02)
            self.speed_est = 0.0 if step < 0.001 else 0.7 * self.speed_est + 0.3 * step / 0.2
        self.pose = (x, y, yaw)
        try:
            mo = self.tf.lookup_transform('map', 'odom', Time())
            ob = self.tf.lookup_transform('odom', 'base_footprint', Time())
        except Exception:
            return True
        self.check_localization(self.now(), _pose2d(mo), _pose2d(ob))
        return True

    def hold_stale_pose(self):
        """True while the newest map pose is older than pose_max_age_s (odometry or AMCL stopped: the TF buffer goes on
        answering with the last one). The robot is then driving blind and a frozen pose looks like a standstill: stop,
        report STUCK, no bids; go on by itself once the pose is fresh again."""
        if self.pose_age <= self.pose_max_age:
            if self.stale_status is not None:
                self.get_logger().warn(f'{self.rid}: the pose is fresh again: resuming')
                self.status, self.stale_status = self.stale_status, None
            return False
        if self.stale_status is None:
            self.get_logger().error(f'{self.rid}: my pose is {self.pose_age:.1f} s old (odometry or localization '
                                    f'stopped): stopping until it is fresh')
            self.stale_status = self.status
            if self.phase == 'recovering':
                if self.recov_handle is not None:
                    self.recov_handle.cancel_goal_async()
                self.recovery_done('pose lost')
            self.stop_following()                # drive() sends the path again afterwards
        self.status = RobotState.STUCK
        return True

    def check_localization(self, t, map_odom, odom_base):
        """Feed the localization watch one sample; a correction beyond loc_jump_m -> localization_lost()."""
        if self.loc_lost is not None:
            return
        if t < self.loc_holdoff_until:              # an initialpose is being applied: that jump is wanted
            self.loc_watch.reset()
            return
        d = self.loc_watch.update(t, map_odom, odom_base)
        if self.loc_watch.lost(d) and self.loc_scope != 'always' and t >= self.loc_scope_until:
            self.get_logger().warn(f'{self.rid}: AMCL corrected my pose by {d:.2f} m within '
                                   f'{self.loc_watch.window_s:.0f} s outside a recovery: pose kept (loc_watch_scope '
                                   f'{self.loc_scope})')
            self.loc_watch.reset()
        elif self.loc_watch.lost(d):
            self.localization_lost(f'AMCL moved my pose {d:.2f} m within {self.loc_watch.window_s:.0f} s without odometry '
                                   f'moving there')

    def localization_lost(self, why):
        """Stop on a lost pose: a path, a recovery or a reservation computed from it would be wrong (B5r3)."""
        self.loc_lost = why
        x, y, yaw = self.pose
        self.get_logger().error(f'{self.rid}: localization lost: {why}; believed ({x:.2f},{y:.2f},'
                                f'{math.degrees(yaw):+.0f}); stopping until relocalized (initialpose)')
        self.cancel_recovery()
        self.stop_following()
        if self.task is not None and not self.loaded:
            self.give_back('localization lost', stuck=True)
        elif self.leg is not None:
            self.legs.insert(0, self.leg); self.leg = None
        self.phase, self.status = 'lost', RobotState.STUCK

    def on_initialpose(self, m):
        """Any initialpose (an operator in RViz, or the agent's own bay relocalization) restarts the watch; it also
        ends a 'localization lost' stop."""
        self.loc_watch.reset()
        self.loc_holdoff_until = self.now() + 2.0
        if self.loc_lost is None:
            return
        self.get_logger().warn(f'{self.rid}: relocalized (initialpose): resuming after "{self.loc_lost}"')
        self.loc_lost = None
        self.leg_fail = 0
        if self.task is not None and self.legs:
            self.phase, self.retry_at, self.status = 'retry', self.now(), RobotState.IDLE
        else:
            self.phase, self.status, self.idle_since = 'idle', RobotState.IDLE, self.now()

    # ------------------------------------------------------------------ auction
    def pending_tasks(self):
        return sorted((t for t in self.tasks.values() if t.task_id not in self.claims and t.task_id not in self.done),
                      key=lambda t: rules.task_order(t.priority, self.first_seen.get(t.task_id, stamp_s(t.stamp)), t.task_id))

    def available(self):
        return (self.task is None and self.phase in ('idle', 'driving') and not self.bid_pending
                and not (self.bms and self.must_charge) and not self.paused() and not self.out_of_service)

    def bid_block(self, t):
        """(kind, text) for why this robot can't bid on `t` now, None if it can. `kind` is stable (what changes the
        verdict); `text` adds the numbers. auction() bids only where this is None, so the [bid] lines can't drift from it."""
        if self.out_of_service:
            return 'out_of_service', 'out of service'
        if self.paused():
            return 'paused', 'paused'
        if self.task is not None:
            return f'busy:{self.task.task_id}', f'busy with {self.task.task_id}'
        if self.phase not in ('idle', 'driving'):
            return f'phase:{self.phase}', f'busy: {self.phase}'
        if self.moved_gate is not None and self.moved_since(self.moved_gate) < self.giveback_min_move:
            return 'unmoved', (f'gave a task back for no progress and has moved {self.moved_since(self.moved_gate):.2f} m '
                               f'of {self.giveback_min_move:.1f} m since')
        if t.task_id in self.gave_back and self.now() - self.gave_back[t.task_id] < self.giveback_cooldown:
            return (f'cooldown:{t.task_id}', f'gave {t.task_id} back for no progress {self.now() - self.gave_back[t.task_id]:.0f} s '
                    f'ago (cooldown {self.giveback_cooldown:.0f} s)')
        if self.bms and self.must_charge:
            return 'charging', (f'charging: soc {100 * self.battery:.0f} % below {100 * self.cp.low:.0f} % '
                                f'(works again from {100 * self.cp.resume:.0f} %)')
        if self.bms:
            need = self.task_need(t)
            if not can_take(self.battery, need, self.cp):
                return 'battery', (f'battery: soc {100 * self.battery:.0f} % - need {100 * need:.0f} % '
                                   f'(incl. x{self.cp.safety} margin) < reserve {100 * self.cp.reserve:.0f} % after reaching a charger')
        if self.handshake:
            for n in (t.origin_id, t.dest_id):
                if n and self.graph.kind.get(self.graph.id(n)) == 'bay' and self.station_down(self.graph.id(n)):
                    return f'arm_down:{n}', f'arm out of service at {n}'
        if any(self.graph.id(n) in b for n in (t.origin_id, t.dest_id) if n for b in self.cut_off()):
            return 'blocked', 'a silent robot blocks its bin or bay'
        return None

    def log_eligibility(self):
        """One INFO `[bid]` line per task each time this robot's verdict or reason for it changes (not every round).
        The eligible line, with its cost, is written by send_bid."""
        pending = self.pending_tasks()
        live = {t.task_id for t in pending}
        for tid in [k for k in self.bid_verdict if k not in live]:
            del self.bid_verdict[tid]
        for t in pending:
            blocked = self.bid_block(t)
            if blocked is None:
                continue
            if self.bid_verdict.get(t.task_id) != blocked[0]:
                self.bid_verdict[t.task_id] = blocked[0]
                self.get_logger().info(f'[bid] {self.rid} {t.task_id} round {t.round} cost=- eligible=no reason={blocked[1]}')

    def task_need(self, t):
        """State of charge this task would cost, up to reaching a charger afterwards (energy.task_need)."""
        stops, dwell = [self.graph.id(t.origin_id)], 0.0
        if t.type != Task.GOTO:
            stops.append(self.graph.id(t.dest_id)); dwell = self.station_dwell + self.bin_dwell
        return task_need(self.graph, self.start_node(), stops, dwell, self.drain.rate, self.chargers, self.cp)

    def auction(self):
        now = self.now()
        # finished or withdrawn tasks: only their ids stay (self.done), or this tick grows with every task of the shift
        # (on_claim may have seen the end of a task before its offer: checked here, not there)
        for tid in [k for k in self.tasks if k in self.done]:
            t = self.tasks.pop(tid)
            self.first_seen.pop(tid, None); self.bid_verdict.pop(tid, None)
            for r in range(t.round + 1):
                self.bids.pop((tid, r), None); self.my_bids.pop((tid, r), None); self.decided.discard((tid, r))
        # 1) decide every closed round (all agents run this with the same bids -> same winner)
        for t in list(self.tasks.values()):
            key = (t.task_id, t.round)
            if key in self.decided or not rules.closed(now, stamp_s(t.stamp), self.bid_window) or t.task_id in self.claims:
                continue
            self.decided.add(key)
            bids = self.bids.get(key, {})
            if not bids:
                continue
            winner = rules.winner(bids)
            if winner == self.rid and self.task is None and not self.paused() and not self.out_of_service:
                self.claim_and_start(t)
        # 2) bid on the most urgent open task we haven't bid on yet
        self.log_eligibility()
        if not self.available():
            return
        for t in self.pending_tasks():
            key = (t.task_id, t.round)
            if self.bid_block(t):                      # the one eligibility check (also what [bid] logs)
                continue                               # one it can't do never holds it back
            if key in self.my_bids or rules.closed(now, stamp_s(t.stamp), self.bid_window):
                if self.strict_order and now - stamp_s(t.stamp) < self.bid_window + self.strict_wait:
                    return                             # wait for this round's result or the task's re-offer
                continue
            self.bid_pending = True
            self.estimate(self.start_node(), self.graph.id(t.origin_id), lambda cost, t=t: self.send_bid(t, cost))
            return

    def start_node(self):
        return self.route[self.next_idx] if self.phase == 'driving' and self.next_idx < len(self.route) else self.last_node

    def estimate(self, start, goal, cb):
        if start == goal:
            cb(0.0); return
        g = ComputeRoute.Goal(); g.start_id, g.goal_id, g.use_start, g.use_poses = start, goal, False, False
        if not self.route_client.wait_for_server(timeout_sec=0.0):
            self.bid_pending = False; return
        tok = self.bid_req.send(wallclock.monotonic())
        fut = self.route_client.send_goal_async(g)

        def got_handle(f):
            h = f.result()
            if not self.bid_req.current(tok):
                return                                   # abandoned (answer came too late)
            if not h.accepted:
                self.bid_req.clear(); self.bid_pending = False; return

            def got_result(r):
                if self.bid_req.ack(tok):
                    res = r.result().result
                    cb(self.graph.route_length([n.nodeid for n in res.route.nodes]) / self.speed
                       if res.error_code == 0 else None)
            h.get_result_async().add_done_callback(got_result)
        fut.add_done_callback(got_handle)

    def send_bid(self, t, cost):
        self.bid_pending = False
        if cost is None or not self.available():
            return
        if self.bms:
            cost += bid_penalty_s(self.battery, self.cp)   # work drifts to fuller robots
        b = Bid(stamp=self.get_clock().now().to_msg(), task_id=t.task_id, round=t.round, robot_id=self.rid,
                cost=float(cost))
        self.my_bids[(t.task_id, t.round)] = cost
        if self.bid_verdict.get(t.task_id) != 'eligible':
            self.bid_verdict[t.task_id] = 'eligible'
            self.get_logger().info(f'[bid] {self.rid} {t.task_id} round {t.round} cost={cost:.1f} eligible=yes')
        self.on_bid(b)
        self.send(self.pub_bid, b)

    def claim_and_start(self, t):
        self.claims[t.task_id], self.claim_round[t.task_id] = self.rid, t.round
        self.set_charger(None)
        self.send(self.pub_claim, Claim(stamp=self.get_clock().now().to_msg(), resource_type=Claim.TASK,
                                     resource_id=t.task_id, robot_id=self.rid, action=Claim.CLAIM, round=t.round))
        o = self.graph.id(t.origin_id)
        if t.type == Task.GOTO:
            legs = [Leg(o, 0.0, RobotState.TO_PICK)]
        elif t.type == Task.FETCH_FROM_STATION:
            legs = [Leg(o, self.station_dwell, RobotState.TO_PICK, station=True),
                    Leg(self.graph.id(t.dest_id), self.bin_dwell, RobotState.TO_DROP, transfer=Transfer.ROBOT_TO_BIN)]
        else:
            legs = [Leg(o, self.bin_dwell, RobotState.TO_PICK, transfer=Transfer.BIN_TO_ROBOT),
                    Leg(self.graph.id(t.dest_id), self.station_dwell, RobotState.TO_DROP, station=True)]
        self.get_logger().info(f'{self.rid}: won {t.task_id} ({t.origin_id} -> {t.dest_id or "-"})')
        self.start_legs(legs, task=t)

    def abort_task(self):
        """Drop the task (CANCEL, an outranking peer, a release on my behalf, give_back) and go idle. Any task can be
        dropped during its pickup dock (the deck is still empty there), so every bay goal is cancelled too; standing
        in the bay, the robot first backs out to the staging pose (review 2026-11-05 finding 1: the DockRobot goal kept
        driving while the idle agent could send a FollowPath, or the dock finished for a task that no longer existed
        and the robot stood nose-in at the pedestal, where a forward-only path can't leave)."""
        gave_up = self.dock_state == 'gave_up'
        bay_goal = self.cancel_bay_goals()
        self.stop_align_move()
        self.listen_scan(False)
        self.task, self.legs, self.loaded, self.stuck_since = None, [], False, None
        self.noroute_since, self.noroute_parked = None, False
        self.cancel_recovery()
        self.recoveries.clear(); self.recov_blocked.clear()
        self.stop_following()
        self.phase = 'idle'; self.status = RobotState.IDLE; self.idle_since = self.now()
        if bay_goal and self.in_bay():
            self.phase = 'bay_leave'                     # no new work until out (available() needs idle / driving)
            name = self.graph.name[self.route[-1]]
            if gave_up:                                  # it couldn't dock or back out: an operator acknowledges first
                self.status, self.dock_state = RobotState.STUCK, 'gave_up'
                self.get_logger().warn(f'{self.rid}: task dropped in {name} after giving up docking: staying until '
                                       f'an operator acknowledges')
            elif self.paused():                          # an operator PAUSE: nothing drives until RESUME (ADR-047;
                # an empty robot paused 120 s gives its task back and backed out of the bay mid-pause, c61_ops)
                self.dock_state, self.dock_retry_at, self.backout_why = 'backout_wait', self.now(), 'task dropped'
                self.get_logger().warn(f'{self.rid}: task dropped while in {name}, paused: backing out after the RESUME')
            else:
                self.get_logger().warn(f'{self.rid}: task dropped while in {name}: backing out to its staging pose')
                self.back_out(name, 'task dropped')

    def cancel_bay_goals(self):
        """Cancel every DockRobot / back-out / bay-exit goal, running or still waiting for its acceptance (a late
        acceptance is cancelled on arrival: its token is stale). True if any docking state was active."""
        reqs = (self.dock_req, self.backout_req, self.exitbk_req)
        handles = [h for h in (self.dock_handle, self.backout_handle, self.exitbk_handle) if h is not None]
        active = bool(handles) or any(r.sent_at is not None for r in reqs) or self.dock_state is not None or \
            self.phase == 'bay_exit'
        for h in handles:
            h.cancel_goal_async()
        for r in reqs:
            r.clear()
        self.dock_handle = self.backout_handle = self.exitbk_handle = None
        self.dock_state, self.docked, self.backout_t0 = None, False, None
        return active

    # ------------------------------------------------------------------ legs
    def start_legs(self, legs, task):
        self.task, self.legs = task, list(legs)
        self.next_leg(first=True)

    def next_leg(self, first=False):
        if not first and self.leg is not None and self.task is not None and self.task.type != Task.GOTO and \
                self.leg.drive_status == RobotState.TO_PICK:
            self.loaded = True                 # the pickup leg is done: the box is on the deck
        if not first and self.leg is not None and self.task is not None and not self.legs:
            self.finish_task()
            return
        if not self.legs:
            self.phase, self.status, self.leg = 'idle', RobotState.IDLE, None
            self.idle_since = self.now()
            return
        self.leg = self.legs.pop(0)
        self.status = self.leg.drive_status
        self.dock_state, self.dock_fails, self.docked = None, 0, False
        self.control_fails = 0
        start = self.start_node()
        if self.backed_off_bay(start):
            start = self.graph.succ[start][0]   # plan from the bay's exit: on_route's lead-in runs from where I stopped
        if start == self.leg.target:
            self.arrived(); return
        self.phase, self.route_pending, self.leg_fail = 'routing', True, 0
        g = ComputeRoute.Goal(); g.start_id, g.goal_id, g.use_start, g.use_poses = start, self.leg.target, False, False
        self.route_client.wait_for_server(timeout_sec=2.0)
        tok = self.route_req.send(wallclock.monotonic())
        self.route_client.send_goal_async(g).add_done_callback(lambda f, tok=tok: self.on_route_handle(f, tok))

    def on_route_handle(self, f, tok):
        h = f.result()
        if not self.route_req.current(tok):
            return                                   # abandoned request (answered too late)
        if not h.accepted:
            self.get_logger().warn(f'{self.rid}: route request rejected, retrying')
            self.route_req.clear()
            self.legs.insert(0, self.leg); self.leg = None
            self.phase, self.retry_at = 'retry', self.now() + 2.0
            return
        h.get_result_async().add_done_callback(lambda r, tok=tok: self.on_route(r, tok))

    def on_route(self, f, tok):
        if not self.route_req.ack(tok):
            return
        res = f.result().result
        self.route_pending = False
        if self.reopen_edge is not None:                 # the closure was only for this re-route
            self.reopen_edge = None
            self.sync_edges()
        if res.error_code != 0 or not res.route.nodes:
            self.get_logger().warn(f'{self.rid}: no route to {self.graph.name[self.leg.target]} (error {res.error_code}), '
                                   f'retrying', throttle_duration_sec=30.0)
            self.noroute_since = self.noroute_since or self.now()
            self.legs.insert(0, self.leg); self.leg = None
            self.phase, self.retry_at = 'retry', self.now() + 2.0     # tick() re-plans the leg
            return
        self.noroute_since = None
        self.route = [n.nodeid for n in res.route.nodes]
        self.path = res.path
        if self.route[0] != self.last_node and self.pose is not None:
            self.prepend_lead_in(self.route[0])
        self.node_idx = self.index_nodes(self.route, self.path)
        self.stop_at = self.stop_nodes(self.route)
        if self.stop_at:
            self.square_stop_corners()
        self.next_idx = 1 if self.route[0] == self.last_node else 0
        self.phase, self.follow_end, self.wait_s = 'driving', None, 0.0

    def prepend_lead_in(self, n):
        """The route starts at the node ahead (re-planned while driving): prepend a straight stretch from where the
        robot is to that node, so the controller's path starts at the robot. Without it the first node counted as
        reached at once, and a route that doubled back past the robot on the other lane pulled MPPI onto that stretch
        (facing the wrong way: 'Failed to make progress' forever, 2026-09-25)."""
        x0, y0, _ = self.pose
        x1, y1 = self.graph.pos[n]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.1:
            return
        yaw = math.atan2(y1 - y0, x1 - x0)
        tmpl = self.path.poses[0] if self.path.poses else None
        lead = []
        for i in range(int(L / 0.05)):
            p = PoseStamped()
            p.header = tmpl.header if tmpl is not None else self.path.header
            p.pose.position.x, p.pose.position.y = x0 + (x1 - x0) * i * 0.05 / L, y0 + (y1 - y0) * i * 0.05 / L
            p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            lead.append(p)
        self.path.poses = lead + list(self.path.poses)

    def stop_nodes(self, route):
        """Route indices where the controller's path must end so the robot stops and turns in place: sharp turns
        (>= 80 deg) next to a short link (< 1.5 m) — U-turns across the 1.1 m lane spacing and turns across a lane
        into an aisle. A path that doubles back 1.1 m apart lets MPPI cut across the U and stall (2026-09-25)."""
        out = set()
        for k in range(1, len(route) - 1):
            a, b, c = route[k - 1], route[k], route[k + 1]
            turn = abs(math.remainder(self.graph.heading(b, c) - self.graph.heading(a, b), math.tau))
            if turn >= math.radians(80) and min(self.graph.dist(a, b), self.graph.dist(b, c)) < 1.5:
                out.add(k)
            # turning into a nose-in spur (charger / parking bay): stop on the lane, turn, drive straight in. Taking
            # the smoothed corner put the robot into the 1.7 m spur at an angle; forward-only, it can't remove that
            # offset in 1.7 m: 26 cm off a charger, 41 cm off a parking bay, final approach retried forever (2026-09-25)
            # same for any final approach that starts with a sharp turn less than 2.5 m before the goal: the first bay
            # of an aisle is 1.5 m past the turn off the street (0.32 m off at aisle_0_bay_0, 2026-09-25)
            elif turn >= math.radians(60) and k == len(route) - 2 and (
                    self.graph.kind.get(c) in ('charger', 'parking') or self.graph.dist(b, c) < 2.5):
                out.add(k)
        return out

    def square_stop_corners(self):
        """At every turn stop, the path's smoothed arc becomes the sharp corner (square_corner), so the stretch ends on
        the node with the incoming heading (the robot stops on the lane) and the next starts there heading out (it turns
        in place). Later corners first, so the earlier indices stay valid; node indices are recomputed after."""
        poses = list(self.path.poses)
        tmpl = poses[0] if poses else None
        for k in sorted(self.stop_at, reverse=True):
            a, n, c = (self.graph.pos[self.route[i]] for i in (k - 1, k, k + 1))
            pts = [(p.pose.position.x, p.pose.position.y) for p in poses]
            i_s, i_e, seg, _ = square_corner(pts, self.node_idx[k], a, n, c)
            new = []
            for x, y, yaw in seg:
                p = PoseStamped()
                p.header = tmpl.header if tmpl is not None else self.path.header
                p.pose.position.x, p.pose.position.y = x, y
                p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                new.append(p)
            poses[i_s:i_e + 1] = new
        self.path.poses = poses
        self.node_idx = self.index_nodes(self.route, self.path)

    def index_nodes(self, route, path):
        """Path-pose index closest to each route node, walking forward (corners are smoothed, so 'closest')."""
        pts = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
        out, i = [], 0
        for n in route:
            nx, ny = self.graph.pos[n]
            best, bi = 1e9, i
            for j in range(i, len(pts)):
                d = math.hypot(pts[j][0] - nx, pts[j][1] - ny)
                if d < best:
                    best, bi = d, j
                elif best < 0.6 and d > best + 0.3:
                    break
            out.append(bi); i = bi
        return out

    # ------------------------------------------------------------------ driving with reservations
    def drive(self):
        x, y, _ = self.pose
        # progress: the robot's nearest path index tells which nodes are behind it
        pts = self.path.poses
        lo = self.node_idx[self.next_idx - 1] if self.next_idx > 0 else 0   # node 0 may lie ahead (lead-in)
        hi = min(len(pts), self.node_idx[min(self.next_idx + 1, len(self.route) - 1)] + 1)
        ridx = min(range(lo, max(hi, lo + 1)), key=lambda j: math.hypot(pts[j].pose.position.x - x, pts[j].pose.position.y - y))
        self.docking = self.dock_bays and self.leg is not None and self.leg.station and len(self.route) >= 2 and \
            self.graph.kind.get(self.route[-1]) == 'bay'
        while self.next_idx < len(self.route) and self.node_reached(self.next_idx, ridx, x, y):
            if self.next_idx == len(self.route) - 1 and not self.final_reached(x, y):
                break   # the final node counts only when the controller reports arrival (or see final_reached)
            self.last_node = self.route[self.next_idx]
            self.next_idx += 1
            self.leg_fail = 0          # controller failures count per node
        if self.next_idx >= len(self.route):
            if self.follow_state == GoalStatus.STATUS_EXECUTING:
                self.stop_following()
            self.arrived(); return
        me = Peer(self.rid, x, y, self.reserved, self.wait_s)
        held = self.reserved
        self.reserved, self.blocked = plan_reservations(self.graph, self.route, self.next_idx, me, self.live_peers(), held,
                                                        self.tp, extend=self.has_quorum and not self.paused())
        if self.docking and not self.docked and self.next_idx >= len(self.route) - 1 and \
                self.route[-2] not in self.reserved:
            # the bay zone = bay + its staging node, held until the dock is accurate: a re-dock backs out to the
            # staging pose, and with the next robot already waiting there (0.19 m behind the docked robot's tail) the
            # undock aborted on a collision, three times in 20 s -> STUCK, and after the operator's ACK the bay and its
            # queue deadlocked for the rest of the shift (fleet run 2026-10-03). Released once docked accurately; the
            # next robot still can't pre-stage there while the bay is held (traffic rule 6: the staging node is inside
            # the bay's turning room, fleet run 2026-10-19), so it waits one queue node further back.
            self.reserved.insert(0, self.route[-2])
        if not self.has_quorum or self.paused():
            # isolated: stop at the next node I hold (peers, which can't hear me, keep seeing my last reservation);
            # paused by an operator: the same stop
            nxt = self.route[self.next_idx]
            if nxt in self.reserved:
                self.reserved = self.reserved[:self.reserved.index(nxt) + 1]
        # drive only onto nodes my peers have acknowledged (the rest are published, waiting for their acks)
        ok = self.confirm()
        ahead = []
        for n in self.reserved:
            if n not in self.route[self.next_idx:]:
                continue
            if n not in ok:
                self.ack_waits += 1
                break
            ahead.append(n)
        if not ahead:
            # hold: stop before the next node
            if self.follow_end is not None:
                self.stop_following()
            self.status_wait(True)
            self.maybe_break_deadlock()
            return
        self.apply_speed_zone(x, y)
        end_node = ahead[-1]
        end_k = self.route.index(end_node, self.next_idx)
        turn_stops = [k for k in self.stop_at if self.next_idx <= k < end_k]
        if turn_stops:                                   # stop and turn in place first
            end_k = min(turn_stops); end_node = self.route[end_k]
        staging = False
        if self.docking and end_k == len(self.route) - 1:
            if self.next_idx < len(self.route) - 1:          # first stop at the staging node (precise) ...
                end_k = len(self.route) - 2; end_node = self.route[end_k]
                staging = True
            else:                                            # ... then the last edge is the docking controller's
                self.status_wait(False)
                self.start_dock()
                return
        elif self.docking and end_k == len(self.route) - 2:
            staging = True
        final = end_k == len(self.route) - 1
        self.status_wait(self.blocked and self.speed_est < 0.05)
        self.maybe_break_deadlock()
        if self.follow_end != end_node or self.follow_state in (GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED):
            if self.follow_state == GoalStatus.STATUS_ABORTED:
                self.leg_fail += 1
                if self.leg_fail % 3 == 0 and self.clear_local.service_is_ready():
                    self.clear_local.call_async(ClearEntireCostmap.Request())   # stale obstacles are the usual cause
                if self.leg_fail >= self.recover_after and self.start_recovery():
                    return
                if self.leg_fail > 8:
                    self.status = RobotState.STUCK
                    self.get_logger().warn(f'{self.rid}: controller keeps failing near {self.graph.name[self.route[self.next_idx]]}')
            # precise stop also where the robot turns in place right before a precise final approach: stopping
            # 0.25 m past the turn node (loose checker, arriving at street speed) carried a 0.3 m sideways offset
            # straight into the first bay of an aisle (2026-09-25)
            pre_final = end_k == len(self.route) - 2 and end_k in self.stop_at
            sent = self.send_path(ridx, self.node_idx[end_k], (final or pre_final or staging) and self.leg.precise)
            self.follow_end = end_node
            if not sent:
                # the robot is already at or past the segment's end (a dock aborted past the staging node, chain 38
                # base2): nothing to send, so no result would ever come and the agent waited the shift out; count it
                # as an attempt the controller gave up on, which the node's own fallback handles
                self.follow_state = GoalStatus.STATUS_ABORTED
                self.get_logger().warn(f'{self.rid}: already past {self.graph.name[end_node]}: no path to send',
                                       throttle_duration_sec=20.0)

    def node_reached(self, k, ridx, x, y):
        n = self.route[k]
        if self.follow_state == GoalStatus.STATUS_SUCCEEDED and self.follow_end == n:
            return True     # the controller finished a segment ending here (hold point / turn stop)
        d = math.hypot(self.graph.pos[n][0] - x, self.graph.pos[n][1] - y)
        if self.docking and k == len(self.route) - 2:
            # docking starts from a standstill at the staging node (a precise stop, or the stop given up on close by)
            # (after 3 failed tries anyway: docking copes with an offset, the accuracy check re-docks if it shows, and
            # an undock backs the robot out to a staging pose aligned with the bay)
            return self.follow_end == n and (self.follow_state == GoalStatus.STATUS_SUCCEEDED or (
                self.follow_state == GoalStatus.STATUS_ABORTED and (d < self.staging_tol or self.leg_fail >= 3)))
        if k in self.stop_at and k < len(self.route) - 1:
            # a turn stop counts only once the robot has actually stopped there — passing within 0.25 m while still
            # braking used to drop the stop, so the robot turned on the move (0.3 m off into aisle_0_bay_0)
            # ... or, after the controller gave up on it 3 times, anyway: a turn stop only exists so the robot turns in
            # place, never worth getting stuck on (0.36 m off park_5_access, facing away, retried forever, 2026-09-25)
            return self.follow_end == n and self.follow_state == GoalStatus.STATUS_ABORTED and (
                d < self.arrive_tol or self.leg_fail >= 3)
        return ridx >= self.node_idx[k] or d < 0.25

    def final_reached(self, x, y):
        """Arrival at the leg's last node: the controller succeeded; or the precise final approach gave up while the
        robot stands within `arrive_tol_m` — a forward-only robot can't remove a sideways offset once it is on top of
        the goal (MPPI aborts on no progress, forever: seen 2026-09-25 at 13 and 26 cm); or at a charger the BMS
        reports the contacts closed."""
        if self.docking:
            if self.dock_state == 'settling' and self.settled():
                self.check_dock(self.dock_name)
            elif self.dock_state == 'settling' and self.settle_since is not None and self.settle_t0 is not None and \
                    self.settle_at is not None and self.settle_since - self.settle_t0 > self.settle_timeout:
                self.dock_failed(self.dock_name, f'docked but still moving {self.settle_timeout:.0f} s later')
            elif self.dock_state == 'localizing':
                self.localize_at_bay(self.dock_name)
            return self.dock_state == GoalStatus.STATUS_SUCCEEDED
        if self.follow_state == GoalStatus.STATUS_SUCCEEDED:
            return True
        n = self.route[-1]
        d = math.hypot(self.graph.pos[n][0] - x, self.graph.pos[n][1] - y)
        tol = self.arrive_tol_parking if n in self.parking else self.arrive_tol
        if self.follow_state == GoalStatus.STATUS_ABORTED and d < tol:
            self.get_logger().info(f'{self.rid}: at {self.graph.name[n]} within {100 * d:.0f} cm (final approach gave up)')
            return True
        return self.bms and self.charging and n in self.chargers and d < 0.4

    def apply_speed_zone(self, x, y):
        """Speed limit = slowest zone among the current lane and the next one if it starts within lookahead."""
        k = self.next_idx
        kinds = []
        if k > 0:
            kinds.append(self.graph.edge_kind.get((self.route[k - 1], self.route[k]), 'street'))
        nx, ny = self.graph.pos[self.route[k]]
        if k + 1 < len(self.route) and math.hypot(nx - x, ny - y) < self.zone_lookahead:
            kinds.append(self.graph.edge_kind.get((self.route[k], self.route[k + 1]), 'street'))
        pct = min((self.zones.get(kd, 100.0) for kd in kinds), default=100.0)
        if self.deck_sensor and self.loaded:
            pct = min(pct, self.loaded_pct)
            # a turn ahead (within the lookahead): slow before entering it
            for j in range(max(k, 1), min(k + 2, len(self.route) - 1)):
                a, b, c = self.route[j - 1], self.route[j], self.route[j + 1]
                bx, by = self.graph.pos[b]
                turn = abs(math.remainder(self.graph.heading(b, c) - self.graph.heading(a, b), math.tau))
                if turn > math.radians(30) and math.hypot(bx - x, by - y) < self.zone_lookahead:
                    pct = min(pct, self.turn_pct)
        if pct != self.speed_pct or self.now() - self.speed_sent_at > 2.0:
            m = SpeedLimit(percentage=True, speed_limit=float(pct if pct < 100.0 else 0.0))   # 0 = no limit
            m.header.stamp = self.get_clock().now().to_msg()
            self.pub_speed.publish(m)
            self.speed_pct, self.speed_sent_at = pct, self.now()

    # ------------------------------------------------------------------ deadlock breaking
    def waits(self):
        """robot -> robot it waits for, for every yielding robot (from heartbeats + my own state); silent robots
        (ghosts) hold their frozen nodes and wait for nobody."""
        t = wallclock.monotonic()
        states = {rid: s for rid, (s, rx) in self.peers.items() if t - rx < self.peer_timeout}
        held = {rid: set(s.reserved_nodes) for rid, s in states.items()}
        ghosts = self.ghosts()
        held.update({rid: set(h) for rid, (_, _, h) in ghosts.items()})
        held[self.rid] = set(self.reserved)
        holder = lambda n, me: min((r for r, h in held.items() if r != me and n in h), default=None)
        w = {rid: holder(s.route[0], rid) for rid, s in states.items() if s.status == RobotState.YIELDING and s.route}
        if self.phase == 'driving' and self.next_idx < len(self.route):
            w[self.rid] = holder(self.route[self.next_idx], self.rid)
        return w, states, ghosts

    def maybe_break_deadlock(self):
        """A cycle of robots each waiting for the next never resolves by waiting: the highest id in the cycle
        re-routes around its blocked lane (every member computes the same cycle from the same heartbeats, so
        exactly one yields). Also re-route after a long block behind a robot that isn't moving (stuck), and after
        deadlock_after_s behind a silent one."""
        if not self.has_quorum or self.wait_s < self.deadlock_s or self.now() - self.last_reroute < 20.0 or self.next_idx == 0:
            return
        w, states, ghosts = self.waits()
        chain, cycle = wait_chain(self.rid, w)
        if cycle and self.rid in cycle and self.parking:
            goals = {r: states[r].goal_node for r in cycle if r in states}
            goals[self.rid] = self.goal_node()
            breaker = spot_breaker(cycle, goals, self.parking)
            if breaker is not None:
                if breaker == self.rid:
                    self.repick_spot(f'deadlock cycle {cycle}')
                return                                   # the one heading for a spot gives way: no lane closed
        if not cycle and self.graph.kind.get(self.route[self.next_idx]) in ('queue', 'bay'):
            # a dock queue is the only way into its bay: re-routing around a blocked queue edge finds no route (405)
            # and retried every 2.5 min for a whole shift behind a STUCK robot at the bay (2026-10-03) — wait in line
            return
        end = states.get(chain[-1])
        long_block = chain[-1] in ghosts or (self.wait_s > self.blocked_reroute_s and end is not None and (
            end.status == RobotState.STUCK or end.wait_s > self.blocked_reroute_s))
        if (cycle and self.rid in cycle and self.rid == max(cycle)) or long_block:
            why = f'deadlock cycle {cycle}' if cycle else f'blocked {self.wait_s:.0f}s behind {chain[1:]}'
            self.reroute_around(self.route[self.next_idx - 1], self.route[self.next_idx], why)

    def repick_spot(self, why):
        """Deadlocked on the way to a parking spot: head for another one (traffic.spot_breaker)."""
        cur = self.leg.target if self.leg is not None else None
        if cur not in self.parking or self.next_idx == 0:
            return False
        new = self.pick(self.route[self.next_idx - 1], [p for p in self.parking if p != cur])
        if new is None:
            return False
        self.last_reroute = self.now()
        self.get_logger().warn(f'{self.rid}: {why} -> heading for {self.graph.name[new]} instead of {self.graph.name[cur]}')
        self.stop_following()
        self.legs.insert(0, Leg(new, self.leg.dwell_s, self.leg.drive_status, final_precise=self.leg.precise))
        self.last_node, self.phase = self.route[self.next_idx - 1], 'rerouting'
        self.next_leg(first=True)
        return True

    def reroute_around(self, a, b, why):
        eid = self.graph.edge_id.get((a, b))
        if eid is None or self.leg is None or self.edges() is None:
            return
        self.last_reroute = self.now()
        self.get_logger().warn(f'{self.rid}: {why} -> closing {self.graph.name[a]}->{self.graph.name[b]} for me and re-routing')
        self.reopen_edge = eid
        self.sync_edges()
        self.stop_following()
        self.legs.insert(0, self.leg)
        self.last_node, self.phase = a, 'rerouting'   # start_node() must be where I stand, not the blocked node
        self.next_leg(first=True)        # route from where I stand to the same target, without that lane

    def status_wait(self, waiting):
        if waiting:
            self.wait_s += 0.2
            if self.status != RobotState.STUCK:
                self.status = RobotState.YIELDING
        else:
            self.wait_s = 0.0
            if self.leg is not None and self.status == RobotState.YIELDING:
                self.status = self.leg.drive_status

    def start_dock(self):
        """Dock on the bay's marker (the robot stands at the staging node, the bay is reserved and acknowledged)."""
        if self.dock_state == 'backout_wait' and self.now() >= self.dock_retry_at:
            return self.back_out(self.graph.name[self.route[-1]], self.backout_why)
        if self.dock_state == 'retry' and self.now() >= self.dock_retry_at or self.dock_state == 'restaging':
            self.dock_state = None                       # (restaging: called only once the staging node is reached)
        if self.dock_state is not None:
            return                                       # running / done / waiting for the retry
        if self.follow_handle is not None or self.follow_end is not None:
            self.stop_following()
        name = self.graph.name[self.route[-1]]
        if not self.dock_client.server_is_ready():
            self.get_logger().warn(f'{self.rid}: no docking server for {name}', throttle_duration_sec=10.0)
            return
        g = DockRobot.Goal(use_dock_id=True, dock_id=name, navigate_to_staging_pose=False)
        self.dock_state, self.dock_t0 = 'sending', self.now()
        self.get_logger().info(f'{self.rid}: docking at {name}')
        tok = self.dock_req.send(wallclock.monotonic())
        self.dock_client.send_goal_async(g).add_done_callback(lambda f, name=name, tok=tok: self.on_dock_handle(f, name, tok))

    def on_dock_handle(self, f, name, tok=None):
        h = f.result()
        if tok is not None and not self.dock_req.ack(tok):
            if h.accepted:
                h.cancel_goal_async()            # abandoned (resent after a lost ack): must not drive
            return
        if not h.accepted:
            self.dock_failed(name, 'goal rejected')
            return
        self.dock_handle = h
        h.get_result_async().add_done_callback(lambda r, name=name, h=h: self.on_dock_done(r, name, h))

    def on_dock_done(self, r, name, h=None):
        if h is not None:
            if h is not self.dock_handle:
                return                           # a re-polled result already handled, or an abandoned goal's
            self.dock_handle = None
        res, status = r.result().result, r.result().status
        if status == GoalStatus.STATUS_SUCCEEDED and res.success:
            # docked only at a confirmed standstill: the docking server's 'success' comes while the 60 kg robot still
            # creeps a few mm (~5 mm/s, ~1 s) — the cell's dock sensor and its interlock then disagreed under a
            # descending arm (fleet run 2026-10-02). final_reached() finishes it (settled() then check_dock()).
            self.dock_state, self.settle_since, self.dock_name, self.dock_retries = 'settling', None, name, res.num_retries
            self.check_unknown_since, self.settle_at, self.settle_t0 = None, None, self.now()
        else:
            self.dock_failed(name, f'error {res.error_code} {res.error_msg}'.strip(), res.error_code, res.error_msg)

    def settled(self):
        """Docking: the robot has stayed within settle_tol_m (3 mm) of one place for the time the check needs. Measured in
        odometry where there is one: real encoders and AMCL never repeat a pose to the digit, so "no motion at all"
        would never come true on a robot (and AMCL can still correct the map pose after the stop)."""
        here, now = self.odom_pose(), self.now()
        if here is None:
            if self.speed_est > 0.0:
                self.settle_since = None
                return False
        elif self.settle_at is None or math.hypot(here[0] - self.settle_at[0], here[1] - self.settle_at[1]) > \
                self.settle_tol:
            self.settle_at, self.settle_since = here, now        # moved: the time starts again from this place
            return False
        self.settle_since = self.settle_since or now
        # long enough for the standstill mean of the marker detections (standstill_dock: >= 10 at ~25 Hz)
        return now - self.settle_since >= (max(0.5, self.det_window) if self.dock_bays else 0.5)

    def check_dock(self, name):
        """Settled: accurate enough -> docked; else back out to staging and dock again."""
        err, srv, sd = self.dock_error(), self.server_dock_error(), self.standstill_dock()
        if err is None:
            # no accuracy figure (a TF lookup failed, e.g. the buffer not yet filled after a restart): judge it on the
            # next ticks, then from the server pose; never accept a dock nobody could judge (review 2026-11-05 finding 5)
            self.check_unknown_since = self.check_unknown_since or self.now()
            if self.now() - self.check_unknown_since < self.check_unknown_s:
                return                                   # the standstill figure first: the server pose was 16 mm off
            if srv is None:
                self.check_unknown_since = None
                self.get_logger().warn(f'{self.rid}: docked at {name} but no accuracy figure for '
                                       f'{self.check_unknown_s:.0f} s: backing out to dock again')
                self.dock_fails += 1
                if self.dock_fails >= 3:
                    return self.give_up_dock(name)
                self.back_out(name, 'dock accuracy unknown')
                return
            err = srv
        self.check_unknown_since = None
        if err is not None and srv is not None:
            self.get_logger().info(f'{self.rid}: dock check at {name}: standstill mean of {sd[4] if sd else 0} detections '
                                   f'{1000 * math.hypot(err[0], err[1]):.1f} mm {"" if sd else "(too few: server pose) "}'
                                   f'/ server pose {1000 * math.hypot(srv[0], srv[1]):.1f} mm')
        if err is not None and (math.hypot(err[0], err[1]) > self.dock_tol or abs(err[2]) > self.dock_tol_yaw):
            self.get_logger().warn(f'{self.rid}: docked at {name} but {1000 * err[0]:+.0f} / {1000 * err[1]:+.0f} mm, '
                                   f'{math.degrees(err[2]):+.1f} deg off: backing out to dock again')
            self.dock_fails += 1
            if self.dock_fails >= 3:
                return self.give_up_dock(name)
            self.back_out(name, 'inaccurate dock')
            return
        self.dock_state, self.reloc_at, self.reloc_tries = 'localizing', -1e9, 0
        self.localize_at_bay(name)

    def mark_docked(self, name):
        err = self.dock_error()
        self.docked, self.dock_state = True, GoalStatus.STATUS_SUCCEEDED
        self.get_logger().info(f'{self.rid}: docked at {name} in {self.now() - self.dock_t0:.1f} s'
                               + (f' ({self.dock_retries} retries)' if self.dock_retries else '')
                               + (f', {1000 * math.hypot(err[0], err[1]):.0f} mm / {math.degrees(err[2]):+.1f} deg'
                                  if err is not None else ''))

    def on_detection(self, m):
        q = m.pose.orientation
        t = self.now()
        self.dets.append((t, m.pose.position.x, m.pose.position.y, 2 * math.atan2(q.z, q.w), m.header.frame_id))
        while self.dets and t - self.dets[0][0] > 5.0:
            self.dets.pop(0)

    def standstill_dock(self):
        """The dock pose from the mean of the last det_window s of marker detections (>= 10, all since the robot
        settled), shifted from the marker apex to the dock by marker_to_dock; None if there are too few."""
        t0 = max(self.now() - self.det_window, self.settle_since or 0.0)
        d = [x for x in self.dets if x[0] >= t0]
        if len(d) < 10 or len({x[4] for x in d}) != 1:
            return None
        mx, my = sum(x[1] for x in d) / len(d), sum(x[2] for x in d) / len(d)
        myaw = math.atan2(sum(math.sin(x[3]) for x in d), sum(math.cos(x[3]) for x in d))
        return (mx - self.marker_to_dock * math.cos(myaw), my - self.marker_to_dock * math.sin(myaw), myaw, d[0][4],
                len(d))

    def dock_error(self):
        """(along, across, yaw) of base_footprint relative to the dock: from the standstill mean of the marker
        detections while settling or localizing at a bay, else the docking server's refined dock pose. None if unknown."""
        sd = self.standstill_dock() if self.dock_state in ('settling', 'localizing') else None
        return self.dock_error_from(sd)

    def server_dock_error(self):
        """dock_error() against the docking server's refined dock pose only (for the comparison in the log)."""
        return self.dock_error_from(None)

    def dock_error_from(self, sd):
        if sd is not None:
            dxp, dyp, dyaw, frame, _ = sd
            try:
                t = self.tf.lookup_transform(frame, 'base_footprint', Time())
            except Exception:
                return None
            r = t.transform.rotation
            ryaw = math.atan2(2 * (r.w * r.z + r.x * r.y), 1 - 2 * (r.y * r.y + r.z * r.z))
            dx, dy = t.transform.translation.x - dxp, t.transform.translation.y - dyp
            c, s = math.cos(dyaw), math.sin(dyaw)
            return c * dx + s * dy, -s * dx + c * dy, math.remainder(ryaw - dyaw, math.tau)
        m = self.dock_pose_msg
        if m is None:
            return None
        try:
            t = self.tf.lookup_transform(m.header.frame_id, 'base_footprint', Time())
        except Exception:
            return None
        q = m.pose.orientation
        dyaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        r = t.transform.rotation
        ryaw = math.atan2(2 * (r.w * r.z + r.x * r.y), 1 - 2 * (r.y * r.y + r.z * r.z))
        dx, dy = t.transform.translation.x - m.pose.position.x, t.transform.translation.y - m.pose.position.y
        c, s = math.cos(dyaw), math.sin(dyaw)
        return c * dx + s * dy, -s * dx + c * dy, math.remainder(ryaw - dyaw, math.tau)

    def bay_yaw(self, nid):
        """A bay's docked heading: along its one entry lane (the robot drives straight in, nose to the pedestal; the
        lane graph's surveyed yaws agree: receiving_bay 180, outbound_bay 0). None if the bay has no single entry."""
        preds = [a for a, succ in self.graph.succ.items() if nid in succ]
        return self.graph.heading(preds[0], nid) if len(preds) == 1 else None

    def bay_pose_from_dock(self):
        """Docked at a bay: (x, y, yaw) in map from the bay's lane-graph pose and the marker-measured dock error (in
        the dock's frame). The heading is the bay's plus the marker-measured yaw error, never AMCL's own (review
        2026-11-05 finding 3); without a bay heading, AMCL's yaw as before."""
        nid = self.graph.by_name.get(self.dock_name)
        err = self.dock_error()
        if nid is None or self.graph.kind.get(nid) != 'bay' or err is None or self.pose is None:
            return None
        (bx, by), byaw = self.graph.pos[nid][:2], self.bay_yaw(nid)
        if byaw is None:
            byaw = self.pose[2] - err[2]
        c, s = math.cos(byaw), math.sin(byaw)
        return bx + c * err[0] - s * err[1], by + s * err[0] + c * err[1], math.remainder(byaw + err[2], math.tau)

    def localize_at_bay(self, name):
        """Accurately docked, before reporting it: AMCL within reloc_tol of the bay's pose and the robot still -> docked.
        Else reset AMCL (resent every reloc_every s, 3 times at most, then docked anyway with a warning: the cell's
        interlock then shows what is wrong). Not at a bay (a charger), or a suspect dock: docked at once."""
        p = self.bay_pose_from_dock()
        off = None if p is None else math.hypot(p[0] - self.pose[0], p[1] - self.pose[1])
        yaw_off = 0.0 if p is None else abs(math.remainder(p[2] - self.pose[2], math.tau))
        if off is not None and off > self.reloc_max:
            self.get_logger().error(f'{self.rid}: docked at {name} but AMCL is {off:.2f} m from the bay: not '
                                    f're-localizing (check the dock and the map)')
            off = None
        close = off is not None and off <= self.reloc_tol and yaw_off <= self.reloc_tol_yaw
        if off is None or (close and self.speed_est == 0.0):
            return self.mark_docked(name)
        if close or self.now() - self.reloc_at < self.reloc_every:
            return                                       # reset applied, the speed estimate settling; or reset in flight
        if self.reloc_tries >= 3:
            self.get_logger().warn(f'{self.rid}: AMCL still {off:.2f} m / {math.degrees(yaw_off):.1f} deg off {name} '
                                   f'after 3 resets: reporting docked')
            return self.mark_docked(name)
        self.reloc_tries, self.reloc_at = self.reloc_tries + 1, self.now()
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'          # stamp 0: AMCL takes the latest odom transform (robot at standstill)
        m.pose.pose.position.x, m.pose.pose.position.y = p[0], p[1]
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(p[2] / 2), math.cos(p[2] / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = 0.02 ** 2
        m.pose.covariance[35] = math.radians(2.0) ** 2
        self.pub_initialpose.publish(m)
        self.get_logger().info(f'{self.rid}: re-localizing at {name} before reporting docked: AMCL {off:.2f} m / '
                               f'{math.degrees(yaw_off):.1f} deg off the bay (marker-measured pose)')

    def back_out(self, name, why):
        """Reverse out of the bay to its staging pose (the docking server's undock, ≤ 0.15 m/s inside the bay's marked
        zone) and dock again from there. Docking again from inside the bay instead "succeeds" at once with the same
        error. A blocked back-out is retried, not counted as a docking attempt. The target is the bay's staging node
        whatever the robot's pose (backout_plan): a retry never aims further out than the first attempt."""
        self.dock_state, self.backout_why = 'undocking', why
        self.backout_t0 = self.backout_t0 or self.now()
        how, d = ('undock', 0.0) if self.pose is None else backout_plan(
            self.pose, self.graph.pos[self.route[-1]], self.graph.pos[self.route[-2]], self.staging_tol,
            self.undock_from_bay)
        if how == 'done':
            return self.backed_out(name)
        if how == 'backup':
            g = BackUp.Goal(speed=self.backout_speed, time_allowance=Duration(sec=int(d / self.backout_speed) + 10))
            g.target.x = d
            self.get_logger().info(f'{self.rid}: {d:.2f} m short of the staging pose of {name}: backing up')
            fut = self.backup_client.send_goal_async(g)
        else:
            fut = self.undock_client.send_goal_async(UndockRobot.Goal(dock_type='bay_dock'))
        tok = self.backout_req.send(wallclock.monotonic())
        fut.add_done_callback(lambda f, name=name, tok=tok: self.on_undock_handle(f, name, tok))

    def on_undock_handle(self, f, name, tok=None):
        h = f.result()
        if tok is not None and not self.backout_req.ack(tok):
            if h.accepted:
                h.cancel_goal_async()            # abandoned (resent after a lost ack): must not drive
            return
        if not h.accepted:
            self.backout_blocked(name, 'undock rejected')
            return
        self.backout_handle = h
        h.get_result_async().add_done_callback(lambda r, name=name, h=h: self.on_undock_done(r, name, h))

    def on_undock_done(self, r, name, h=None):
        """UndockRobot or BackUp finished (BackUp's result has no `success`: error_code 0 is success)."""
        if h is not None:
            if h is not self.backout_handle:
                return                           # a re-polled result already handled, or an abandoned goal's
            self.backout_handle = None
        res, status = r.result().result, r.result().status
        if status == GoalStatus.STATUS_SUCCEEDED and getattr(res, 'success', res.error_code == 0):
            return self.backed_out(name)
        self.backout_blocked(name, f'error {res.error_code}')

    def backed_out(self, name):
        self.backout_t0 = None
        if self.phase == 'bay_leave':                    # out of a bay whose task was dropped: idle at the staging pose
            self.get_logger().info(f'{self.rid}: backed out of {name} ({self.backout_why}): idle')
            self.dock_state, self.status, self.idle_since = None, RobotState.IDLE, self.now()
            self.phase = 'idle'
            return
        self.get_logger().info(f'{self.rid}: backed out of {name} ({self.backout_why}): docking again')
        self.dock_state, self.dock_retry_at = 'retry', self.now() + 1.0

    def backout_blocked(self, name, why):
        if self.now() - self.backout_t0 > self.backout_patience:
            self.backout_t0 = None
            self.get_logger().error(f'{self.rid}: can\'t back out of {name} for {self.backout_patience:.0f} s ({why})')
            return self.give_up_dock(name)
        self.get_logger().warn(f'{self.rid}: backing out of {name} blocked ({why}): retrying in 5 s',
                               throttle_duration_sec=20.0)
        self.dock_state, self.dock_retry_at = 'backout_wait', self.now() + 5.0

    def give_up_dock(self, name):
        self.status, self.dock_state = RobotState.STUCK, 'gave_up'
        self.get_logger().error(f'{self.rid}: gave up docking at {name} after {self.dock_fails} attempts: STUCK '
                                f'until an operator acknowledges')

    def in_bay(self):
        """Standing in the bay (nose at the pedestal): leaving it means reversing, which only the undock does."""
        b = self.graph.pos[self.route[-1]] if self.route else None
        return b is not None and self.pose is not None and math.hypot(self.pose[0] - b[0], self.pose[1] - b[1]) < 0.5

    def dock_failed(self, name, why, code=None, msg=''):
        """The docking server gave up (after its own retries). Its recovery can leave the robot anywhere near the bay
        (fleet run 2026-10-03: 1.8 m off, facing away, the marker out of view) and docking from there fails at once —
        it was retried 79 times. So: drive back to the staging node along the lanes (or, from inside the bay, back out
        to it) and dock again from there; after 3 attempts stop and report STUCK until an operator acknowledges
        (OperatorCommand.ACK_FAULT) — as an AMR pauses its mission and calls for a person.
        A 905 (FAILED_TO_CONTROL) uses the control budget, not an attempt, only when it is a late transform: every 905
        seen (63 in c51-c58) came with the server's 'Could not get transform'. A 905 whose error_msg names something
        else (an obstacle, a stuck caster) counts as an attempt (review 2026-11-05 finding 4). Nav2 Jazzy 1.3.13 sends
        an empty error_msg, which is read as a late transform, the only cause seen."""
        late_tf = code == DockRobot.Result.FAILED_TO_CONTROL and (not msg or 'transform' in msg.lower())
        if code == DockRobot.Result.FAILED_TO_CONTROL and not late_tf:
            self.get_logger().warn(f'{self.rid}: docking at {name}: control failure not caused by a late transform '
                                   f'({msg}): counted as an attempt')
        if late_tf and self.control_fails < self.control_fail_budget:
            self.control_fails += 1
            self.get_logger().warn(f'{self.rid}: docking at {name} failed ({why}): control failure '
                                   f'{self.control_fails}/{self.control_fail_budget}, not counted as an attempt')
        else:
            self.dock_fails += 1
            self.get_logger().warn(f'{self.rid}: docking at {name} failed ({why}), attempt {self.dock_fails}')
        if self.dock_fails >= 3:
            return self.give_up_dock(name)
        if self.in_bay():
            self.back_out(name, why)
        else:
            self.restage()

    def restage(self):
        """Drive back to the staging node (the docking leg's second-to-last node) and dock again once there."""
        self.stop_following()
        self.next_idx = len(self.route) - 2
        self.dock_state = 'restaging'
        self.get_logger().info(f'{self.rid}: back to {self.graph.name[self.route[-2]]} to dock again')

    def send_path(self, i0, i1, precise):
        p = Path(); p.header = self.path.header; p.header.stamp = self.get_clock().now().to_msg()
        p.poses = self.path.poses[max(0, i0 - 1): i1 + 1]
        if len(p.poses) < 2:
            return False
        self.sent_path = (p.poses[0].pose.position, p.poses[-1].pose.position, len(p.poses),
                          min(math.hypot(q.pose.position.x - self.pose[0], q.pose.position.y - self.pose[1])
                              for q in p.poses), self.pose)
        g = FollowPath.Goal(); g.path = p; g.controller_id = 'FollowPath'
        g.goal_checker_id = 'precise_goal_checker' if precise else 'general_goal_checker'
        self.follow_state = GoalStatus.STATUS_EXECUTING
        self.follow_handle, self.still_since = None, None
        tok = self.follow_req.send(wallclock.monotonic())
        self.follow_client.send_goal_async(g).add_done_callback(lambda f, tok=tok: self.on_follow_handle(f, tok))
        return True

    def on_follow_handle(self, f, tok):
        h = f.result()
        if not self.follow_req.ack(tok):
            if h.accepted and self.follow_handle is not h:
                h.cancel_goal_async()        # abandoned (stopped, or resent after a lost ack): must not drive
            return
        if not h.accepted:
            self.follow_state = GoalStatus.STATUS_ABORTED; return
        self.follow_handle = h
        h.get_result_async().add_done_callback(lambda r, h=h: self.on_follow_done(h, r))

    def on_follow_done(self, h, r):
        if h is self.follow_handle:
            self.follow_state = r.result().status
            res = r.result().result
            if res.error_code == FollowPath.Result.INVALID_PATH and self.sent_path:
                # MPPI's 'Resulting plan has 0 poses in it': the path's nearest pose lies outside the local costmap
                # around the believed pose. Tell a wrong belief (AMCL) from a wrong slice (agent) from a stale costmap
                # window: the believed pose at send time and the slice's nearest distance to it (B5r2, 2026-11-21).
                a, b, n, d, (x, y, yaw) = self.sent_path
                self.get_logger().warn(
                    f'{self.rid}: FollowPath rejected the path (error {res.error_code} {res.error_msg}): believed '
                    f'({x:.2f},{y:.2f},{math.degrees(yaw):+.0f}), sent {n} poses ({a.x:.2f},{a.y:.2f}) -> '
                    f'({b.x:.2f},{b.y:.2f}), nearest {d:.2f} m', throttle_duration_sec=5.0)

    def stop_following(self):
        if self.follow_handle is not None:
            self.follow_handle.cancel_goal_async()
        self.follow_req.clear()              # a goal still waiting for its acceptance is cancelled when it arrives
        self.stop_align_move()
        self.follow_handle, self.follow_end, self.follow_state = None, None, None

    def arrived(self):
        self.last_node = self.leg.target if self.leg else self.last_node
        self.exitbk_from = None
        self.reserved = [self.last_node]
        self.follow_handle, self.follow_end, self.follow_state = None, None, None
        if self.bin_align and self.leg and self.leg.transfer in (Transfer.BIN_TO_ROBOT, Transfer.ROBOT_TO_BIN) and \
                self.task is not None:
            return self.start_align()
        self.begin_dwell()

    # ------------------------------------------------------------------ onto the bin (bin_align.py)
    def start_align(self):
        self.phase, self.status = 'aligning', RobotState.AT_STATION
        self.align_t0, self.align_moves, self.align_scan, self.align_seen = self.now(), 0, None, None
        self.align_tick, self.align_sum = self.now(), 0.0
        self.align_from = self.now() + 0.3               # a standstill first, then only scans taken after this
        self.listen_scan(True)

    def listen_scan(self, on):
        """The scan is subscribed to only while aligning: a safety scanner's 33 Hz x 1,350 points cost a Python node a core."""
        if on and self.align_sub is None:
            self.align_sub = self.create_subscription(LaserScan, 'scan', lambda m: setattr(self, 'align_scan', m), QoSProfile(
                depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT))
        elif not on and self.align_sub is not None:
            self.destroy_subscription(self.align_sub)
            self.align_sub, self.align_scan = None, None

    def mount_of(self, frame):
        if self.scan_mount is None:
            try:
                t = self.tf.lookup_transform('base_footprint', frame, Time()).transform
            except tf2_ros.TransformException:
                return None                              # not there yet: the next tick asks again
            self.scan_mount = (t.translation.x, t.translation.y, 2.0 * math.atan2(t.rotation.z, t.rotation.w))
        return self.scan_mount

    def align(self):
        """Every tick while aligning: measure standing still; creep the measured distance; measure again. Without a clear
        view of the posts, or after the tries, the transfer goes ahead as it did before, and says so."""
        now = self.now()
        if self.paused():
            self.stop_align_move()
            self.align_from, self.align_t0, self.align_tick = now + 0.3, now, now
            return
        if now - self.align_tick > 1.0:                  # held up in between (localization lost): the clock starts again
            self.align_from, self.align_t0 = now + 0.3, now
        self.align_tick = now
        if self.align_handle is not None or self.align_req.sent_at is not None:
            if now > self.align_until:                   # acknowledgement or result lost: by now the move is over even if
                self.stop_align_move()                   # the server did accept it, so measure where it stands
                self.align_from = now + 0.3
            return
        if now - self.align_t0 > self.align_timeout:
            return self.end_align('the posts were not seen' if self.align_seen is None else 'out of time')
        m = self.align_scan
        if m is None or now < self.align_from or stamp_s(m.header.stamp) < self.align_from:
            return
        mount = self.mount_of(m.header.frame_id)
        if mount is None:
            return
        self.align_scan = None                           # each scan once
        got = measure(scan_points(m.ranges, m.angle_min, m.angle_increment, mount), self.rack)
        if got is None:
            self.align_from = now + 1.0                  # the fit costs the agent tens of ms: not at every tick
            return
        self.align_seen = got['ahead']
        if abs(got['ahead']) <= self.align_tol:
            return self.end_align()
        if self.align_moves >= self.align_tries:
            return self.end_align(f'still off after {self.align_moves} moves')
        believed = self.believed_ahead()
        self.align_sum += got['ahead']
        if abs(self.align_sum) > self.align_max or (believed is not None and
                                                    abs(got['ahead'] - believed) > self.align_max):
            return self.end_align(f'not believed (map pose says {believed}): not moving')
        client, d = (self.drive_client, got['ahead']) if got['ahead'] > 0 else (self.backup_client, -got['ahead'])
        if not client.server_is_ready():
            return self.end_align('no behavior server')
        g = (DriveOnHeading if got['ahead'] > 0 else BackUp).Goal(
            speed=self.align_speed, time_allowance=Duration(sec=int(d / self.align_speed) + 5))
        g.target.x = d
        self.align_moves += 1
        self.align_until = now + d / self.align_speed + 5.0
        tok = self.align_req.send(wallclock.monotonic())
        client.send_goal_async(g).add_done_callback(lambda f, tok=tok: self.on_align_handle(f, tok))

    def believed_ahead(self):
        """How far ahead the bin is by the map pose (m), None without one. Racks repeat: a fit alone can be a bin off."""
        if self.pose is None:
            return None
        gx, gy = self.graph.pos[self.last_node]
        x, y, yaw = self.pose
        return round((gx - x) * math.cos(yaw) + (gy - y) * math.sin(yaw), 3)

    def on_align_handle(self, f, tok):
        h = f.result()
        if not self.align_req.ack(tok) or self.phase != 'aligning':
            if h.accepted:
                h.cancel_goal_async()                    # abandoned: must not drive
            return
        if not h.accepted:
            self.align_from = self.now() + 0.3
            return
        self.align_handle = h
        h.get_result_async().add_done_callback(lambda r, h=h: self.on_align_done(h))

    def on_align_done(self, h):
        if h is self.align_handle:                       # done or blocked: either way the next measurement decides
            self.align_handle = None
            self.align_from = self.now() + 0.3

    def stop_align_move(self):
        if self.align_handle is not None:
            self.align_handle.cancel_goal_async()
        self.align_handle = None
        self.align_req.clear()

    def end_align(self, why=None):
        self.stop_align_move()
        self.listen_scan(False)
        name = self.graph.name[self.last_node]
        off = 'unknown' if self.align_seen is None else f'{1000 * self.align_seen:+.0f} mm'
        text = f'{self.rid}: at {name}: offset to the bin {off} after {self.align_moves} move(s), {self.now() - self.align_t0:.1f} s'
        if why:
            self.get_logger().warn(f'{text}: {why}')
        else:
            self.get_logger().info(text)
        self.begin_dwell()

    def begin_dwell(self):
        if self.leg and self.leg.dwell_s > 0:
            self.phase, self.status = 'dwelling', RobotState.AT_STATION
            self.dwell_until = self.now() + self.leg.dwell_s
            if self.leg.transfer is not None and self.task is not None:
                if self.leg.transfer == Transfer.BIN_TO_ROBOT:
                    self.loaded = True           # the deck starts pulling the box in
                self.send(self.pub_transfer, Transfer(stamp=self.get_clock().now().to_msg(), kind=self.leg.transfer,
                                                   task_id=self.task.task_id, robot_id=self.rid, pallet=-1, slot=-1,
                                                   bin_id=self.task.bin_id, duration_s=float(self.leg.dwell_s)))
        else:
            self.next_leg()

    def load_check(self):
        """Deck load before leaving a transfer: None = fine, else why not to leave (yet)."""
        if not self.deck_sensor or self.task is None or self.task.type == Task.GOTO:
            return None
        want = 1 if self.leg.drive_status == RobotState.TO_PICK else 0
        if self.deck_load == want:
            return None
        return {0: 'no carton on the deck after the pickup', 1: 'carton still on the deck after the drop',
                2: 'carton shifted on the deck'}.get(self.deck_load, 'no deck load reading')

    def leave_transfer(self):
        """The transfer is done: leave once the deck load sensors agree (a few seconds' grace for the reading)."""
        why = self.load_check()
        if why is None:
            self.load_wait_since = None
            self.leave_bay()
            return
        now = self.now()
        self.load_wait_since = self.load_wait_since or now
        if now - self.load_wait_since > 3.0 and self.status != RobotState.STUCK:
            self.status, self.load_fault = RobotState.STUCK, why
            self.get_logger().error(f'{self.rid}: {why}: staying here until a person clears it')

    def start_recovery(self):
        """The controller has failed recover_after_fails times at this node: back recover_backup_m straight out along the
        reverse heading (Nav2 BackUp; its costmap check includes the rear ultrasonics, collision_monitor watches them
        too), then plan the leg again from the new pose. Not with a robot within recover_clear_m (it may be the cause, and
        the traffic rules, not this, resolve that), not past recover_max per leg target, not without a BackUp server.
        False: nothing started, the caller carries on as before (more aborts -> STUCK)."""
        if self.recover_backup <= 0.0 or self.pose is None or self.leg is None or self.phase != 'driving' or self.docking:
            return False
        key = self.leg.target
        if self.recoveries.get(key, 0) >= self.recover_max or not self.backup_client.server_is_ready():
            return False
        forward = (self.recov_blocked.get(key, False) and self.recover_forward > 0.0
                   and self.drive_client.server_is_ready())
        x, y, _ = self.pose
        near = [p.robot_id for p in self.live_peers() if math.hypot(p.x - x, p.y - y) < self.recover_clear]
        if near:
            self.get_logger().info(f'{self.rid}: controller failing but {near[0]} is within {self.recover_clear:.1f} m: '
                                   f'no back-up', throttle_duration_sec=30.0)
            return False
        self.recoveries[key] = self.recoveries.get(key, 0) + 1
        back = self.recover_forward if forward else backup_distance(
            self.pose, self.graph.pos.get(self.last_node), self.recover_backup, self.recover_backup_max)
        self.get_logger().warn(f'{self.rid}: controller failed {self.leg_fail} times near '
                               f'{self.graph.name[self.route[self.next_idx]]}: recovery {self.recoveries[key]}/'
                               f'{self.recover_max}, ' + (f'forward {back:.2f} m (back-up was blocked)' if forward
                                                          else f'backing {back:.2f} m'))
        self.stop_following()
        if self.clear_local.service_is_ready():
            self.clear_local.call_async(ClearEntireCostmap.Request())
        self.phase, self.recov_t0, self.recov_from = 'recovering', self.now(), (self.pose, self.odom_pose())
        self.loc_scope_until = math.inf                   # the localization watch stops the robot during a recovery
        self.recov_yaw0 = self.odom_yaw()
        self.recov_dist, self.recov_forward_on, self.recov_ok = back, forward, False
        g = (DriveOnHeading if forward else BackUp).Goal(
            speed=self.backout_speed, time_allowance=Duration(sec=int(back / self.backout_speed) + 10))
        g.target.x = back
        tok = self.recov_req.send(wallclock.monotonic())
        client = self.drive_client if forward else self.backup_client
        client.send_goal_async(g).add_done_callback(lambda f, tok=tok: self.on_recov_handle(f, tok))
        return True

    def on_recov_handle(self, f, tok):
        h = f.result()
        if not self.recov_req.ack(tok):
            if h.accepted:
                h.cancel_goal_async()            # abandoned (the task was dropped meanwhile): must not drive
            return
        if not h.accepted:
            return self.recovery_done('recovery goal rejected')
        self.recov_handle = h
        h.get_result_async().add_done_callback(lambda r, h=h: self.on_recov_result(r, h))

    def on_recov_result(self, r, h):
        if h is not self.recov_handle:
            return
        res, status = r.result().result, r.result().status
        ok = status == GoalStatus.STATUS_SUCCEEDED and res.error_code == 0
        self.recov_ok = ok
        self.recovery_done('moved' if ok else f'recovery ended with error {res.error_code} (blocked behind?)')

    def recovery_done(self, why):
        """The back-up is over, however it ended: plan the leg again from where the robot stands (a blocked back-up counts
        as a used recovery, so the failures after it escalate to STUCK as before)."""
        if self.phase != 'recovering':
            return
        d = self.moved_since(self.recov_from) if self.recov_from is not None else 0.0
        if self.leg is not None:
            self.recov_blocked[self.leg.target] = not self.recov_ok or d < self.recover_blocked_frac * self.recov_dist
        self.recov_ok = False
        self.recov_req.clear(); self.recov_handle, self.recov_t0, self.recov_from = None, None, None
        self.recov_yaw0 = None
        self.loc_scope_until = self.now() + self.loc_watch.window_s
        self.get_logger().info(f'{self.rid}: recovery: {why}, moved {d:.2f} m; planning the leg again')
        self.moved_gate = None
        if self.leg is not None:
            self.legs.insert(0, self.leg); self.leg = None
        self.phase, self.retry_at = 'retry', self.now()

    def watch_recovery(self):
        """Cancel a straight recovery whose chassis turns more than recover_pivot_deg (pivoting on a contact)."""
        if self.recover_pivot <= 0.0 or self.recov_yaw0 is None:
            return
        yaw = self.odom_yaw()
        if yaw is None:
            return
        turned = abs(math.atan2(math.sin(yaw - self.recov_yaw0), math.cos(yaw - self.recov_yaw0)))
        if turned > self.recover_pivot:
            if self.recov_handle is not None:
                self.recov_handle.cancel_goal_async()
            self.recov_ok = False
            self.recovery_done(f'the chassis turned {math.degrees(turned):.0f} deg on a straight recovery (pivoting on a '
                               f'contact): stopped')

    def odom_yaw(self):
        """Yaw of base_footprint in odom, None if the transform is unavailable."""
        try:
            t = self.tf.lookup_transform('odom', 'base_footprint', Time())
        except Exception:
            return None
        return _pose2d(t)[2]

    def cancel_recovery(self):
        if self.recov_handle is not None:
            self.recov_handle.cancel_goal_async()
        self.recov_req.clear()
        self.recov_handle, self.recov_t0, self.recov_from, self.recov_yaw0 = None, None, None, None
        if self.loc_scope_until == math.inf:
            self.loc_scope_until = self.now() + self.loc_watch.window_s

    def leave_bay(self, retry=False):
        """Leave the transfer spot. From an arm bay, first back straight out bay_exit_backup_m, then next_leg() plans
        from the bay's exit. The distance counts from where the robot stood when the first BackUp was sent (docked, to
        the marker's 12 mm), never from the bay node in AMCL's pose: AMCL may be up to relocalize_tol_m off at a bay
        (chain 42: 9 cm, and the robot backed only 0.11 m). A resent goal backs only the distance still left. Not at an
        arm bay, switched off, no BackUp server, 3 unanswered sends: leave at once (the turn at the bay, as before)."""
        n = self.last_node
        if self.bay_exit_backup <= 0.0 or self.graph.kind.get(n) != 'bay' or self.pose is None:
            return self.next_leg()
        if not retry or self.exitbk_from is None:
            self.exitbk_from = (self.pose, self.odom_pose())
        left = self.bay_exit_backup - self.moved_since(self.exitbk_from)
        if left < 0.03:
            return self.next_leg()
        if not self.backup_client.server_is_ready() or (retry and self.exitbk_req.tries >= 3):
            return self.exitbk_failed('no BackUp server' if not retry else 'BackUp goal unanswered 3 times')
        self.phase = 'bay_exit'
        g = BackUp.Goal(speed=self.backout_speed, time_allowance=Duration(sec=int(left / self.backout_speed) + 10))
        g.target.x = left
        if not retry:
            self.get_logger().info(f'{self.rid}: backing {left:.2f} m out of {self.graph.name[n]} before turning to '
                                   f'its exit')
        tok = self.exitbk_req.send(wallclock.monotonic(), retry)
        self.backup_client.send_goal_async(g).add_done_callback(lambda f, tok=tok: self.on_exitbk_handle(f, tok))

    def on_exitbk_handle(self, f, tok):
        h = f.result()
        if not self.exitbk_req.ack(tok):
            if h.accepted:
                h.cancel_goal_async()            # abandoned (resent after a lost ack): must not drive
            return
        if not h.accepted:
            return self.exitbk_failed('BackUp rejected')
        self.exitbk_handle = h
        h.get_result_async().add_done_callback(lambda r, h=h: self.on_exitbk_done(r, h))

    def on_exitbk_done(self, r, h):
        """BackUp's result has no `success`: error_code 0 is success."""
        if h is not self.exitbk_handle:
            return                               # a re-polled result already handled, or an abandoned goal's
        self.exitbk_handle = None
        res, status = r.result().result, r.result().status
        if status == GoalStatus.STATUS_SUCCEEDED and res.error_code == 0:
            if self.phase == 'bay_exit':
                self.next_leg()
            return
        self.exitbk_failed(f'error {res.error_code}')

    def exitbk_failed(self, why):
        """A blocked back-up (something behind the robot) still leaves: the turn from wherever it stopped."""
        if self.phase not in ('bay_exit', 'dwelling'):
            return
        self.get_logger().warn(f'{self.rid}: backing out of {self.graph.name[self.last_node]} failed ({why}): turning '
                               f'from here')
        self.next_leg()

    def moved_since(self, p):
        """Distance driven since p = (map pose, odom pose): in the odom frame, which is continuous, when both ends are
        known (AMCL resumes updating once the robot moves and can jump by centimetres: review 2026-11-05 finding 6),
        else in AMCL's map pose."""
        start_map, start_odom = p
        now_odom = self.odom_pose() if start_odom is not None else None
        a, b = (start_odom, now_odom) if now_odom is not None else (start_map, self.pose)
        return math.hypot(b[0] - a[0], b[1] - a[1])

    def odom_pose(self):
        """(x, y) of base_footprint in odom, None if the transform is unavailable."""
        try:
            t = self.tf.lookup_transform('odom', 'base_footprint', Time())
        except Exception:
            return None
        return t.transform.translation.x, t.transform.translation.y

    def backed_off_bay(self, n):
        """Last at bay node n and leave_bay backed out more than 0.05 m: a route from n starts at its one exit instead,
        with on_route's lead-in from here. A path from the bay node itself would pull the controller back towards the
        pedestal while it turns."""
        if self.exitbk_from is None or self.graph.kind.get(n) != 'bay' or self.pose is None or \
                len(self.graph.succ.get(n, [])) != 1:
            return False
        return self.moved_since(self.exitbk_from) > 0.05

    def watch_load(self):
        """While carrying: the carton must stay on the deck, centred. Shifted (sideways, towards the conveyor's end) ->
        stop, the conveyor jogs it back to the centre (as conveyor tops position a load with their end sensors), carry
        on. Lost, or not re-centred within 4 s -> stop where it is (STUCK: a person has to look)."""
        if not self.deck_sensor:
            return
        if self.phase == 'recentring':
            if self.deck_load == 1:
                self.get_logger().info(f'{self.rid}: carton re-centred on the deck, carrying on')
                self.phase, self.recenter_since = 'driving', None
                self.status = self.leg.drive_status if self.leg else self.status
            elif self.now() - self.recenter_since > 4.0 or self.deck_load == 0:
                self.load_fault = 'carton lost from the deck' if self.deck_load == 0 else 'carton would not re-centre'
                self.get_logger().error(f'{self.rid}: {self.load_fault}: stopped')
                self.status, self.phase = RobotState.STUCK, 'load_fault'
            elif self.now() - self.recenter_sent > 1.5 and self.recenter_cli.service_is_ready():
                # still shifted after the 1 s jog: the request may have been lost (DDS under load). A repeat is harmless:
                # the deck ignores it while it is still jogging the carton
                self.recenter_cli.call_async(Trigger.Request())
                self.recenter_sent = self.now()
            return
        if not (self.loaded and self.phase == 'driving') or self.deck_load in (None, 1):
            return
        self.stop_following()
        if self.deck_load == 2 and self.recenter_cli.service_is_ready():
            self.get_logger().warn(f'{self.rid}: carton shifted on the deck: stopping to re-centre it')
            self.recenter_cli.call_async(Trigger.Request())
            self.phase, self.recenter_since = 'recentring', self.now()
            self.recenter_sent = self.recenter_since
            return
        why = 'carton lost from the deck' if self.deck_load == 0 else 'carton shifted on the deck'
        if self.status != RobotState.STUCK:
            self.get_logger().error(f'{self.rid}: {why} while driving: stopped')
        self.status, self.load_fault = RobotState.STUCK, why
        self.phase = 'load_fault'

    def dwell(self):
        """At a bin: the deck's fixed transfer time. At an arm bay: until the station reports this task served."""
        if not (self.leg.station and self.handshake):
            if self.now() >= self.dwell_until:
                self.leave_transfer()
            return
        st = self.station_state(self.leg.target)
        if st is not None and self.task is not None and st.task_id == self.task.task_id and \
                st.state == StationState.BUSY and self.leg.drive_status == RobotState.TO_PICK:
            self.loaded = True                   # the arm is putting the box on the deck
        if st is not None and self.task is not None and st.served_task == self.task.task_id:
            self.leave_transfer()

    def check_station(self):
        """An empty robot whose arm stays out of service (fault, or no heartbeat) gives its task back instead of
        blocking the bay or its queue; the WMS re-offers it once the arm is back. A loaded robot keeps waiting: it
        can't put the box anywhere else."""
        leg = self.leg
        if not (self.handshake and self.task is not None and leg is not None and leg.station
                and leg.drive_status == RobotState.TO_PICK and not self.loaded):
            self.station_down_since = None
            return
        if not self.station_down(leg.target):
            self.station_down_since = None
            return
        now = self.now()
        if self.station_down_since is None:
            self.station_down_since = now
            self.get_logger().warn(f'{self.rid}: {self.graph.name[leg.target]} is out of service')
        elif now - self.station_down_since > self.station_giveup:
            self.station_down_since = None
            self.give_back(f'{self.graph.name[leg.target]} out of service for {self.station_giveup:.0f} s')

    def give_back(self, why, stuck=False):
        """Hand my (empty-deck) task back to the WMS for re-auction and go idle. `stuck`: for no progress, so the robot
        may not take the task again for giveback_cooldown_s, nor any task before it has moved or recovered."""
        t = self.task
        if stuck:
            self.gave_back[t.task_id] = self.now()
            self.moved_gate = (self.pose, self.odom_pose()) if self.pose is not None else None
        self.get_logger().warn(f'{self.rid}: {why}: giving {t.task_id} back')
        self.send(self.pub_claim, Claim(stamp=self.get_clock().now().to_msg(), resource_type=Claim.TASK,
                                        resource_id=t.task_id, robot_id=self.rid, action=Claim.RELEASE, round=t.round))
        self.claims.pop(t.task_id, None)
        self.leg, self.legs = None, []
        self.abort_task()

    def finish_task(self):
        t = self.task
        self.send(self.pub_claim, Claim(stamp=self.get_clock().now().to_msg(), resource_type=Claim.TASK,
                                     resource_id=t.task_id, robot_id=self.rid, action=Claim.DONE, round=t.round))
        self.done.add(t.task_id)
        self.get_logger().info(f'{self.rid}: done {t.task_id} at {self.graph.name[self.last_node]}')
        self.recoveries.clear(); self.recov_blocked.clear()
        self.task, self.leg, self.loaded, self.noroute_parked = None, None, False, False
        self.phase, self.status, self.idle_since = 'idle', RobotState.IDLE, self.now()

    # ------------------------------------------------------------------ charging & parking
    def robots_view(self, with_me=False):
        """Charger view: live robots as they report; a silent one keeps the charger it stands on (its held nodes)
        but heads for none, needs none and can't be asked to give one up (liveness rule 1)."""
        t = wallclock.monotonic()
        out = [ChargerPeer(m.robot_id, m.goal_node, list(m.reserved_nodes), m.battery, bool(m.task_id))
               for m, rx in self.peers.values() if t - rx < self.peer_timeout]
        out += [ChargerPeer(rid, m.last_node, held, 1.0, True) for rid, (m, _, held) in self.ghosts().items()]
        if with_me:
            out.append(ChargerPeer(self.rid, self.goal_node(), list(self.reserved), self.battery, self.task is not None))
        return out

    def pick(self, start, spots, current=None):
        held, cut = self.cut_off()
        if held:
            spots = [c for c in spots if c not in held and c not in cut]   # a silent robot blocks it or its way
        if set(spots) <= set(self.chargers) and self.bms and not self.must_charge and \
                waiting_for_charger(self.chargers, self.robots_view(), self.cp):
            return None                       # a robot low on battery waits for a charger: it goes first
        return pick_charger(self.graph, start, spots, self.rid, self.battery, self.robots_view(), current, self.cp)

    def set_charger(self, c):
        """Announce charger claims/releases on /swarm/claims (for observers; the heartbeat's goal_node is what
        peers decide on)."""
        if c == self.charger:
            return
        for node, action in ((self.charger, Claim.RELEASE), (c, Claim.CLAIM)):
            if node is not None:
                self.send(self.pub_claim, Claim(stamp=self.get_clock().now().to_msg(), resource_type=Claim.DOCK,
                                             resource_id=self.graph.name[node], robot_id=self.rid, action=action))
        self.charger = c

    def go_spot(self, c, why='', redock=False):
        """Drive to a charger or a parking spot (no task)."""
        is_charger = c in self.chargers
        self.set_charger(c if is_charger else None)
        st = RobotState.TO_CHARGE if self.must_charge and is_charger else RobotState.IDLE
        legs = [Leg(c, 0.0, st, final_precise=is_charger)]
        if redock:     # contacts didn't close: back out to the dock's access node and drive in again
            access = next(a for a, succ in self.graph.succ.items() if c in succ)
            legs.insert(0, Leg(access, 0.0, st, final_precise=False))
        verb = 're-docking at' if redock else 'to' if is_charger else 'parking at'
        self.get_logger().info(f'{self.rid}: {verb} {self.graph.name[c]} (battery {100 * self.battery:.0f} %'
                               f'{", must charge" if self.must_charge else ""}{", " + why if why else ""})')
        self.start_legs(legs, task=None)

    def go_park(self, start, why):
        spot = self.pick(start, self.parking)
        if spot is None:
            if not self.no_charger_logged:
                self.get_logger().warn(f'{self.rid}: no free charger or parking spot ({why})')
                self.no_charger_logged = True
            return False
        self.no_charger_logged = False
        self.go_spot(spot, why)
        return True

    def must_give_way(self):
        """Idle on (or heading for) a charger, charged >= resume, and a robot below `low` has none: the fullest
        such robots leave for parking (energy.evictions — every robot computes the same set)."""
        if not self.bms or self.must_charge or self.battery < self.cp.resume or not self.parking:
            return False
        return self.rid in evictions(self.chargers, self.robots_view(with_me=True), self.cp)

    def idle_energy(self):
        """Idle: top up on a free charger (still available for work), go charge because the battery is low, or wait
        on a parking spot when no charger is free. On a charger: make sure the contacts actually closed; give way
        to a waiting low robot once charged enough."""
        if self.task is not None:
            return
        now = self.now()
        if self.last_node in self.chargers:
            self.set_charger(self.last_node)
            if self.must_give_way():
                self.go_park(self.last_node, 'giving the charger to a robot low on battery')
                return
            if not self.bms or self.charging:
                self.dock_check_at, self.redocks = None, 0
            elif self.dock_check_at is None:
                self.dock_check_at = now
            elif now - self.dock_check_at > 10.0 and self.redocks < 2:
                self.get_logger().warn(f'{self.rid}: on {self.graph.name[self.last_node]} but not charging')
                self.redocks += 1
                self.dock_check_at = None
                self.go_spot(self.last_node, redock=True)
            return
        self.set_charger(None)
        if self.last_node in self.parking:
            # parked: move to a charger as soon as one is free, if charging would help
            if self.bms and (self.must_charge or self.battery < self.top_up_below):
                c = self.pick(self.last_node, self.chargers)
                if c is not None:
                    self.go_spot(c, 'a charger came free')
            return
        pending = self.pending_tasks()
        idle_for = now - self.idle_since
        if not (self.must_charge or idle_for > self.idle_park_s or
                (idle_for > self.idle_home_delay and
                 (not pending or (self.bms and not any(can_take(self.battery, self.task_need(t), self.cp) for t in pending))))):
            return
        c = self.pick(self.last_node, self.chargers)
        if c is not None:
            self.no_charger_logged = False
            self.go_spot(c)
        else:
            self.go_park(self.last_node, 'no free charger')

    def energy_status(self):
        if not self.bms:
            return
        if self.battery <= self.cp.critical and not self.charging and self.phase != 'empty':
            self.get_logger().error(f'{self.rid}: battery empty ({100 * self.battery:.1f} %), stopping here')
            self.stop_following(); self.phase, self.status = 'empty', RobotState.STUCK
            return
        if not self.has_quorum:
            return                                 # isolated: no charger decisions on a stale view
        leg = self.leg
        to_spot = self.task is None and leg is not None and self.phase in ('routing', 'driving') and not self.legs
        if to_spot and leg.target in self.chargers:
            leg.drive_status = RobotState.TO_CHARGE if self.must_charge else RobotState.IDLE
            if self.status in (RobotState.IDLE, RobotState.TO_CHARGE):
                self.status = leg.drive_status
            if self.phase == 'driving':
                if self.must_give_way():
                    self.go_park(self.start_node(), 'giving the charger to a robot low on battery')
                    return
                c = self.pick(self.start_node(), self.chargers, current=leg.target)
                if c is None:                             # lost a same-instant race and nothing else is free
                    self.go_park(self.start_node(), 'lost the charger')
                elif c != leg.target:
                    self.go_spot(c, 'lost the race for the other one')
        elif to_spot and leg.target in self.parking and self.phase == 'driving':
            spot = self.pick(self.start_node(), self.parking, current=leg.target)
            if spot is not None and spot != leg.target:
                self.go_spot(spot, 'lost the race for the other one')
        elif self.phase == 'idle' and self.task is None:
            self.status = RobotState.CHARGING if self.charging and self.battery < 0.999 else RobotState.IDLE

    # ------------------------------------------------------------------ heartbeat
    def goal_node(self):
        moving = self.leg is not None and self.phase in ('routing', 'driving', 'rerouting')
        return self.leg.target if moving else self.legs[0].target if self.legs else self.last_node

    def publish_state(self):
        m = RobotState()
        m.stamp = self.get_clock().now().to_msg()
        m.robot_id = self.rid
        m.status = RobotState.ISOLATED if not self.has_quorum else RobotState.PAUSED if self.paused() else self.status
        m.out_of_service = bool(self.out_of_service)
        self.seq += 1
        m.seq = self.seq
        for n in self.reserved:
            self.first_seq.setdefault(n, self.seq)       # first heartbeat that lists the node
        for n in [n for n in self.first_seq if n not in self.reserved]:
            del self.first_seq[n]                        # released: a new hold of it needs new acks
        heard = sorted((rid, s.seq) for rid, (s, _) in self.peers.items())
        m.heard_ids, m.heard_seq = [r for r, _ in heard], [int(q) for _, q in heard]
        m.pose = Pose2D(x=self.pose[0], y=self.pose[1], theta=self.pose[2])
        m.speed, m.battery = float(self.speed_est), float(self.battery)
        m.task_id = self.task.task_id if self.task else ''
        m.mission_id = self.task.mission_id if self.task else ''
        m.task_round = int(self.task.round) if self.task else 0
        m.loaded = bool(self.loaded)
        m.last_node = int(self.last_node)
        m.route = [int(n) for n in self.route[self.next_idx:]] if self.phase == 'driving' else []
        m.reserved_nodes = [int(n) for n in self.reserved]
        m.wait_s = float(self.wait_s)
        m.goal_node = int(self.goal_node())
        m.docked = bool(self.docked and self.phase == 'dwelling')
        self.send(self.pub_state, m)


def main():
    rclpy.init()
    node = SwarmAgent()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
