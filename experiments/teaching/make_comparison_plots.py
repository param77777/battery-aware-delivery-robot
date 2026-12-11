from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
R=Path(__file__).resolve().parents[2];O=R/'outputs/teaching';O.mkdir(parents=True,exist_ok=True);raw=R/'results/raw/final'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white'})
methods=[('Monte Carlo','e2','mc__untuned','#777777'),('SARSA','e2','sarsa__untuned','#d28b19'),('Q-learning','e2','qlearn__untuned','#3b73b9'),('4-step SARSA','e2','nstep__untuned','#9b6bb0'),('Dyna-Q','e2','dyna__untuned','#26a39c'),('Dyna-Q+','e3','dynaplus__kappa','#e46b44'),('ST-Dyna','e5','stdyna__radius0','#a51c55')]
store={};summary=[];sources=[]
for name,folder,stem,color in methods:
 files=sorted((raw/folder).glob(stem+'__S0__seed*.npz'));assert len(files)==10,(name,len(files))
 rho=[];rewards=[];success=[];deaths=[];final=[];lengths=[]
 for f in files:
  with np.load(f) as z:
   ep=z['eval_episode'];v=z['eval_rho'];grid=np.arange(100,10001,100);rho.append(np.interp(grid,ep,v));rewards.append(np.convolve(z['returns'],np.ones(100)/100,'valid')[::100]);success.append(np.mean(z['outcomes'][-500:]==1));deaths.append(np.mean(z['outcomes'][-500:]==2));lengths.append(np.mean(z['lengths'][-500:]));final.append(v[-1])
  sources.append(str(f.relative_to(R)))
 store[name]={'rho':np.array(rho),'reward':np.array(rewards),'color':color,'success':np.array(success),'deaths':np.array(deaths)}
 summary.append({'algorithm':name,'seeds':10,'final_rho_mean':np.mean(final),'final_rho_sd':np.std(final,ddof=1),'delivery_last500_pct':100*np.mean(success),'death_last500_pct':100*np.mean(deaths),'mean_length_last500':np.mean(lengths),'source_arm':folder+'/'+stem})
 print('Loaded',name,flush=True)
pd.DataFrame(summary).to_csv(O/'all_algorithms_summary.csv',index=False)
P=PdfPages(O/'All_Algorithms_Comparison_and_ST_Dyna_Explanation.pdf');figs=[]
def save(fig,name,note):
 fig.text(.07,.035,note,fontsize=9,ha='left',va='bottom',wrap=True);fig.subplots_adjust(bottom=.18,top=.88,left=.09,right=.96)
 fig.savefig(O/(name+'.png'),dpi=170);P.savefig(fig);plt.close(fig);figs.append(name)
fig,ax=plt.subplots(figsize=(12.8,7.2))
for name,d in store.items():
 mean=d['rho'].mean(0);sd=d['rho'].std(0,ddof=1);ax.plot(grid,mean,label=name,color=d['color'],lw=2.5 if name=='ST-Dyna' else 1.8);ax.fill_between(grid,mean-sd,mean+sd,color=d['color'],alpha=.07)
ax.axhline(1,color='black',ls=':',lw=1);ax.set(title='All seven algorithms: exact greedy-policy value',xlabel='Training episode',ylabel='Normalized policy value ρ (higher is better)');ax.legend(ncol=3,loc='lower right');ax.grid(alpha=.15)
save(fig,'01_all_algorithms_policy_value','S0 fixed stations; 10 seeds per arm; 10,000 episodes. Shading: ±1 seed SD. Recorded E2/E3/E5 settings,\nnot a claim that every method was optimally tuned. Curves do not measure delivery percentage.')
fig,ax=plt.subplots(figsize=(12.8,7.2))
for name,d in store.items():
 vals=d['reward'];x=np.arange(vals.shape[1])*100+100;ax.plot(x,vals.mean(0),color=d['color'],label=name,lw=2 if name=='ST-Dyna' else 1.5)
ax.set(title='All seven algorithms: reward collected during training',xlabel='Training episode',ylabel='Mean trailing 100-episode return');ax.legend(ncol=3,loc='lower right');ax.grid(alpha=.15)
save(fig,'02_all_algorithms_training_reward','Same stored S0 runs. Return measures the exploratory behavior policy, unlike the exact greedy-policy score.\nA smoother, higher curve supports learning progress; it does not guarantee safety on every mission.')
fig,ax=plt.subplots(figsize=(12.8,7.2));x=np.arange(7)
ax.bar(x-.19,[r['delivery_last500_pct'] for r in summary],.38,label='Delivered',color='#177e75');ax.bar(x+.19,[r['death_last500_pct'] for r in summary],.38,label='Battery failure',color='#b84c4c');ax.set_xticks(x,[r['algorithm'] for r in summary],rotation=12);ax.set_ylim(0,110);ax.set(title='All seven algorithms: late-training outcomes',ylabel='Percent of last 500 episodes per seed');ax.legend();ax.grid(axis='y',alpha=.15)
save(fig,'03_all_algorithms_delivery_and_death','Denominator: 500 episodes × 10 seeds per algorithm. These are training outcomes under the recorded exploration\nsettings, not the 256-job randomized runtime benchmark. Other outcomes, if any, are not counted as delivery.')
colors={'qlearn':'#3b73b9','dyna':'#26a39c','dynaplus':'#e46b44','stdyna':'#a51c55'};names={'qlearn':'Q-learning','dyna':'Dyna-Q','dynaplus':'Dyna-Q+','stdyna':'ST-Dyna'}
fig,axs=plt.subplots(1,2,figsize=(12.8,7.2))
for ax,scenario,title in zip(axs,['S1','S4'],['New wall','Relocated charger']):
 for algo in names:
  files=sorted((raw/'e4').glob(f'{algo}__*__{scenario}__seed*.npz'));assert len(files)==10
  vals=[]
  for f in files:
   with np.load(f) as z:
    ep=z['eval_episode'];v=z['eval_rho'];gx=np.arange(4500,10001,25);vals.append(np.interp(gx,ep,v))
  ax.plot(gx,np.mean(vals,axis=0),label=names[algo],color=colors[algo],lw=2)
 ax.axvline(5000,color='black',ls='--');ax.set(title=title,xlabel='Training episode',ylabel='Exact normalized value ρ');ax.grid(alpha=.15)
axs[1].legend(loc='lower right');fig.suptitle('Why investigate ST-Dyna? Adaptation after a persistent change',fontweight='bold',fontsize=17)
save(fig,'04_adaptation_wall_and_charger','E4: 10 seeds per method; change after episode 5,000. The graph tests adaptation after long pretraining.\nIt is a different setting from a fresh short mission; a stronger curve here does not establish universal superiority.')
tab=pd.read_csv(R/'results/tables/final_e4.csv');fig,ax=plt.subplots(figsize=(12.8,7.2));scenarios=['S1','S2','S3','S4'];x=np.arange(4)
for j,algo in enumerate(names):
 rows=tab.set_index(['scenario','algo']);y=[rows.loc[(s,algo),'primary_regret'] for s in scenarios];err=[rows.loc[(s,algo),'std_primary_regret'] for s in scenarios]
 ax.bar(x+(j-1.5)*.19,y,.19,yerr=err,capsize=3,color=colors[algo],label=names[algo])
ax.set_xticks(x,['S1: new wall','S2: shortcut','S3: double drain','S4: moved charger']);ax.set(title='Early post-change regret: lower is better',ylabel='Mean of 1 − ρ during episodes 5,000–6,000');ax.legend();ax.grid(axis='y',alpha=.15)
save(fig,'05_post_change_regret','Error bars: SD across 10 seeds. ST-Dyna improves on Dyna-Q in the primary wall and charger tests.\nShortcut evidence is inconclusive; doubled-drain analysis is exploratory. This is not a seven-method change study.')
fig,ax=plt.subplots(figsize=(12.8,7.2));x=np.arange(3)
for j,(name,y,color) in enumerate([('Planner',[252,240,222],'#777777'),('Planner + Dyna-Q',[252,238,225],'#26a39c'),('Planner + ST-Dyna',[252,238,225],'#a51c55')]):
 bars=ax.bar(x+(j-1)*.24,np.array(y)/256*100,.24,label=name,color=color)
 for b,count in zip(bars,y):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,str(count),ha='center',fontsize=10)
ax.set_xticks(x,['Nominal','New wall','Double drain']);ax.set_ylim(0,110);ax.set(title='Short randomized jobs: the learning layer is not a clear winner',ylabel='Delivery rate (%)');ax.legend(loc='lower left');ax.grid(axis='y',alpha=.15)
save(fig,'06_short_missions_planner_vs_learning','256 matched seeds per condition. Bar labels show delivered jobs. Paired ST-Dyna-minus-planner intervals include\nzero. Dyna-Q and ST-Dyna match all terminal outcomes; only 2 ST-Dyna alerts occurred across 768 missions.')
fig=plt.figure(figsize=(12.8,7.2));fig.text(.07,.88,'Why ST-Dyna, rather than claiming it is always best?',fontsize=22,fontweight='bold')
paragraphs=[('Selection rationale','The research question concerns adaptation when a previously learned transition model becomes stale.\nST-Dyna adds a persistent-surprise detector and a local response to the Dyna planning mechanism.'),('What supports the choice','The long fixed-station study shows lower early regret than Dyna-Q for a new wall and a moved charger.\nThis supports studying that mechanism under persistent task context.'),('What the evidence does not support','ST-Dyna is not a universal winner. The shortcut result is inconclusive, comparison with Dyna-Q+\nis not uniformly favorable, and short randomized missions show no conclusive delivery-rate gain.'),('Why not dismiss the other algorithms?','Monte Carlo, SARSA, Q-learning and n-step SARSA test different update rules. Dyna-Q tests model reuse,\nand Dyna-Q+ tests a recency bonus. Their results are necessary baselines, not failed or useless methods.'),('What to say to the teacher','“We selected ST-Dyna to investigate adaptation after change. The plots identify where it helps\nand where its extra mechanism has limited benefit. We do not claim it is the best in every setting.”')]
for y,(title,body) in zip([.74,.59,.44,.29,.14],paragraphs):fig.text(.07,y,title,fontsize=13,fontweight='bold');fig.text(.07,y-.065,body,fontsize=11)
fig.savefig(O/'07_why_st_dyna.png',dpi=170);P.savefig(fig);plt.close(fig);figs.append('07_why_st_dyna');P.close()
(O/'plot_sources.json').write_text(json.dumps({'stationary_files':sources,'adaptation':'Full_Project/Claude/results/raw/final/e4','tables':'Full_Project/Claude/results/tables/final_e4.csv','runtime':'Show_These/Benchmark/missions.csv','figures':figs},indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)
