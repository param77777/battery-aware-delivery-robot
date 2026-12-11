"""Classroom rerun: edit configs/default.yaml, save, then start a NEW process.
Examples (from the repository root):
  python experiments/manual_parameter_lab.py --case carrying --label before
  python experiments/manual_parameter_lab.py --case carrying --label after
Default YAML values are NOT changed by this script. Optional CLI overrides are
for repeatable automated checking; manual editing is the intended classroom flow.
"""
from __future__ import annotations
import argparse,csv,json,sys
from collections import deque
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from rlbot.config import load_config
from rlbot.mission import Mission

# OPTIONAL CODE CHANGE for the disconnected-goal case: False -> True.
# This stops an infeasible job; it does NOT claim a successful delivery.
STOP_UNREACHABLE = False

CASES={
 'carrying':(104,[]),
 'drain':(8,[{'before_step':4,'event':'double_drain'}]),
 'blocked':(3,[{'before_step':5,'event':'block_cell','cell':(0,0)},
               {'before_step':5,'event':'block_cell','cell':(0,2)}]),
 'nominal':(42,[]),
}

def known_reachable(m):
 """BFS uses only the initial floor and walls already sensed, not hidden walls."""
 start=tuple(m.sense()['position']);pickup,dropoff,dock=m.stations
 goals=[dropoff] if m.sense()['carrying'] else [pickup,dropoff]
 free={tuple(c) for c in m.env.base_grid.state_cells if not m.env.base_grid.is_wall(*c)}-m.known_walls
 seen={start};queue=deque([start])
 while queue:
  x,y=queue.popleft()
  for dx,dy in ((0,-1),(0,1),(-1,0),(1,0)):
   nxt=x+dx,y+dy
   if nxt in free and nxt not in seen:seen.add(nxt);queue.append(nxt)
 return all(tuple(g) in seen for g in goals)

def run_case(case,*,cfg=None,seed=None,noise=None,stop_unreachable=False):
 cfg=cfg or load_config();default_seed,events=CASES[case]
 with patch('rlbot.mission.load_config',return_value=cfg):
  m=Mission(default_seed if seed is None else seed)
 effective={'alpha':m.agent.alpha,'gamma':m.agent.gamma,'initial_epsilon':m.agent.epsilon,
            'n_planning':int(cfg.rl.n_planning),'death_penalty':float(cfg.reward.death),
            'epsilon_boost':float(cfg.st_dyna.epsilon_boost),
            'local_radius':0,'warmup_episodes':0,'stop_unreachable':stop_unreachable}
 applied=[]
 while m.outcome is None:
  for event in events:
   if event['before_step']==len(m.frames):
    ok=m.double_drain() if event['event']=='double_drain' else m.block_cell(tuple(event['cell']))
    applied.append(dict(event,applied=bool(ok)))
  if stop_unreachable:
   m._update_map(m.sense())
   if not known_reachable(m):
    m.outcome='unreachable';m.frames[-1]['outcome']='unreachable'
    m.events.append({'before_step':len(m.frames),'event':'known_goal_unreachable'})
    m.frames[-1]['outcome']='unreachable'
    m.frames[-1]['stop_reason']='known_goal_unreachable'
    m.agent.end_episode();break
  m.step(uniforms=None if noise is None else tuple(noise[len(m.frames)-1]))
 record=m.record();record['manual_lab']={'effective_settings':effective,'config_fingerprint':cfg.fingerprint(),
  'interventions':applied,'noise':'original seeded stream' if noise is None else 'paired step-indexed channels',
  'note':'Diagnostic rerun; does not replace historical report or benchmark results.'}
 return record

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--case',choices=[*CASES,'all'],default='carrying');ap.add_argument('--label',default='manual')
 ap.add_argument('--output-dir',type=Path,default=ROOT/'outputs/manual_parameter_lab')
 ap.add_argument('--gamma',type=float);ap.add_argument('--alpha',type=float)
 ap.add_argument('--death',type=float);ap.add_argument('--planning',type=int)
 ap.add_argument('--stop-unreachable',action='store_true');args=ap.parse_args()
 if not args.label.replace('_','').replace('-','').isalnum():ap.error('Use letters, digits, underscores or hyphens for the label.')
 ov={'rl':{},'reward':{}}
 for key,val in [('gamma',args.gamma),('alpha',args.alpha),('n_planning',args.planning)]:
  if val is not None:ov['rl'][key]=val
 if args.death is not None:ov['reward']['death']=args.death
 cfg=load_config().override(ov);folder=args.output_dir/args.label;folder.mkdir(parents=True,exist_ok=True)
 summaries=[]
 for case in CASES if args.case=='all' else [args.case]:
  d=run_case(case,cfg=cfg,stop_unreachable=STOP_UNREACHABLE or args.stop_unreachable)
  path=folder/f'{case}_seed{d["seed"]}.json';path.write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
  settings=d['manual_lab']['effective_settings'];row={'case':case,'seed':d['seed'],'outcome':d['outcome'],
   'steps':d['steps'],'charge_actions':sum(f.get('action')=='Charge' for f in d['frames']),**settings}
  summaries.append(row);print(json.dumps(row));print('Trace:',path)
 (folder/'effective_config.yaml').write_text(cfg.dump_yaml(),encoding='utf-8')
 with (folder/'summary.csv').open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
if __name__=='__main__':main()
