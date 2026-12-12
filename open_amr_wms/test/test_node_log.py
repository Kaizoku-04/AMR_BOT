"""The WMS node's log keeps one call site per severity (c78_dir 2026-12-12: rclpy raised 'Logger severity cannot be
changed between calls' on the first ERROR, a stranded-box alarm, and the WMS died at t=381)."""
import pytest
import rclpy.logging

from open_amr_wms.node import WmsNode


class _Stub:
    def __init__(self, name):
        self._log = rclpy.logging.get_logger(name)

    def get_logger(self):
        return self._log


def test_one_lambda_for_every_level_raises():
    """The mechanism: the old `lambda lvl, text: say[lvl](text)` is one call site, so the second severity raises."""
    log = rclpy.logging.get_logger('wms_log_old')
    say = {'info': log.info, 'warn': log.warning, 'error': log.error}
    old = lambda lvl, text: say[lvl](text)  # noqa: E731
    old('info', 'a')
    with pytest.raises(ValueError, match='severity cannot be changed'):
        old('error', 'b')


def test_say_takes_every_level_in_any_order():
    stub = _Stub('wms_log_new')
    for lvl in ('info', 'error', 'warn', 'info', 'error', 'warn'):
        WmsNode.say(stub, lvl, f'{lvl} line')
