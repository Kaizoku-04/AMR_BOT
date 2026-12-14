"""ADR-030 carrying profile (no MoveIt needed)."""
import sys
import types


def test_plan_params_slows_only_the_ptp_transfer_with_a_carton(monkeypatch):
    """ADR-030: PTP moves carrying a carton at CARRY_VEL/ACC_SCALE of the production PTP profile; LIN and empty PTP keep
    theirs. Stubs moveit.planning so no MoveIt is needed."""
    from open_amr_arm_cell import reach_study as rs

    class Prm:
        def __init__(self, moveit, name):
            self.name = name
            self.max_velocity_scaling_factor, self.max_acceleration_scaling_factor = 0.8, 0.4

    mod = types.ModuleType('moveit.planning')
    mod.PlanRequestParameters = Prm
    monkeypatch.setitem(sys.modules, 'moveit', types.ModuleType('moveit'))
    monkeypatch.setitem(sys.modules, 'moveit.planning', mod)
    prm = rs.plan_params(object())
    assert prm['place'].name == 'lin_place'
    assert prm[(True, True)] is prm[(True, False)] and prm[(True, False)].name == 'lin'
    assert prm[(False, False)].name == 'ptp' and prm[(False, True)] is not prm[(False, False)]
    assert prm[(False, False)].max_velocity_scaling_factor == 0.8
    assert abs(prm[(False, True)].max_velocity_scaling_factor - 0.8 * rs.CARRY_VEL_SCALE) < 1e-12
    assert abs(prm[(False, True)].max_acceleration_scaling_factor - 0.4 * rs.CARRY_ACC_SCALE) < 1e-12
    assert rs.CARRY_VEL_SCALE == rs.CARRY_ACC_SCALE == 0.75
