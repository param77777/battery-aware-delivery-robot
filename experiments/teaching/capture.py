from pathlib import Path
import sys,json,numpy as np
from unittest.mock import patch
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from rlbot.config import load_config
from rlbot.mission import Mission
cfg=load_config().override({'rl':{'gamma':.99,'alpha':.1,'n_planning':20}})
with patch('rlbot.mission.load_config',return_value=cfg):a=Mission(42);b=Mission(42)
(R/'outputs/teaching').mkdir(parents=True,exist_ok=True)
steps=[]
for t in range(1,11):
 backups=[];a.agent.planning_trace_hook=backups.append
 prior=a.agent.Q.copy();f=a.step();g=b.step()
 assert f==g and np.array_equal(a.agent.Q,b.agent.Q)
 assert len(backups)==20
 steps.append({'step':t,'frame':f,'backups':backups,'model_pairs':a.agent.n_visited_pairs,'total_backups':a.agent.planning_updates})
Path(R/'outputs/teaching/planning_backup_trace.json').write_text(json.dumps({'seed':42,'controller':'planner_stdyna','config':{'gamma':.99,'alpha':.1,'n_planning':20},'passive_trace_verified':True,'steps':steps},indent=2),encoding='utf-8')
print('Verified: 10 real steps, 200 logged backups; traced and untraced Q tables/actions identical.')
print('Step6 pair count:',steps[5]['model_pairs'],'unique sampled pairs:',len(set(x['pair_id'] for x in steps[5]['backups'])))
