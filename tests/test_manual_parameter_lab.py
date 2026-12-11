from rlbot.config import load_config
from rlbot.mission import Mission
from experiments.manual_parameter_lab import known_reachable,run_case

def test_guard_uses_only_sensed_walls():
 m=Mission(3)
 assert known_reachable(m)
 assert m.block_cell((0,0)) and m.block_cell((0,2))
 assert known_reachable(m)  # hidden walls cannot be used by the guard
 m.known_walls.update({(0,0),(0,2)})
 assert not known_reachable(m)

def test_guard_stops_disconnected_job_without_claiming_delivery():
 record=run_case('blocked',stop_unreachable=True)
 assert record['outcome']=='unreachable'
 assert record['steps']==11
 assert record['frames'][-1]['outcome']=='unreachable'
 assert any(e['event']=='known_goal_unreachable' for e in record['events'])

def test_guard_preserves_a_feasible_nominal_delivery():
 a=run_case('nominal');b=run_case('nominal',stop_unreachable=True)
 assert a['outcome']==b['outcome']=='delivered'
 assert a['frames']==b['frames']
