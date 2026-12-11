from pathlib import Path
import json,math,wave
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
R=Path(__file__).resolve().parents[2];W=R/'.cache/planning_video';O=R/'outputs/teaching';D=json.loads((O/'planning_backup_trace.json').read_text());step=D['steps'][5];B=step['backups'];FPS=12
fontpath='C:/Windows/Fonts/arial.ttf';boldpath='C:/Windows/Fonts/arialbd.ttf'
def font(s,b=False):return ImageFont.truetype(boldpath if b else fontpath,s)
BG='#101923';FG='#e9f0f5';MUT='#a8bac8';TEAL='#4bd7bc';GOLD='#ffca74';RED='#ff8e8e'
acts=['Up','Down','Left','Right','Charge'];model={b['pair_id']:b for b in B};model=sorted(model.items());pairids=[x[0] for x in model]
def draw(scene,i=0):
 im=Image.new('RGB',(1280,720),BG);d=ImageDraw.Draw(im)
 def t(x,y,s,size=23,col=FG,b=False):d.text((x,y),s,font=font(size,b),fill=col)
 t(35,22,'ONE REAL STEP  |  TWENTY MODEL BACKUPS',35,b=True)
 titles=['What happens after one robot step?','Actual real transition: seed 42, step 6','How the model samples experience','Backup 1: the exact recorded calculation','20 sampled backups, shown in recorded order','20 computational updates; no extra robot movement']
 t(35,78,titles[scene],24,TEAL,True)
 t(35,132,'ROBOT POSITION: PAUSED',20,GOLD,True)
 grid=step['frame']['grid'];gx=35;gy=177;tile=45
 for y,row in enumerate(grid):
  for x,c in enumerate(row):
   fill={'#':'#354552','.':'#e2e7e8','P':'#8bd6ad','D':'#80c0ef','C':'#e9c777'}[c]
   d.rectangle((gx+x*tile,gy+y*tile,gx+(x+1)*tile-2,gy+(y+1)*tile-2),fill=fill)
   if c in 'PDC':d.text((gx+x*tile+14,gy+y*tile+10),c,font=font(21,True),fill='#15212a')
 x,y=step['frame']['sensors']['position'];cx=gx+x*tile+21;cy=gy+y*tile+21;d.ellipse((cx-13,cy-13,cx+13,cy+13),fill='#a51c55');d.text((cx-7,cy-12),'R',font=font(18,True),fill='white')
 t(35,480,'Real step: 6',25,b=True);t(35,521,'Move: Left | reward: -1',21);t(35,556,'(5,4) -> (4,4)',22);t(35,597,'Battery: 1 | cargo: empty',20,MUT)
 current=B[i] if scene in (3,4) else None
 t(350,133,'LEARNED MODEL: 5 REMEMBERED STATE-ACTION PAIRS',21,GOLD,True)
 headers=['Pair','State s','Action','Observed successor counts'];xs=[366,444,555,700]
 d.rectangle((350,174,1245,207),fill='#243649')
 for x0,h in zip(xs,headers):t(x0,181,h,18,b=True)
 for row,(pid,b) in enumerate(model):
  yy=210+row*32;fill='#25574f' if current and pid==current['pair_id'] else '#182735';d.rectangle((350,yy,1245,yy+30),fill=fill)
  vals=[str(pid),str(b['state']),acts[b['action']],', '.join(f"{q['state']} ({q['count']:g})" for q in b['outcomes'])]
  for x0,v in zip(xs,vals):t(x0,yy+4,v,19)
 if current:
  b=current;t(350,390,f"BACKUP {b['backup']:02d} / 20",28,TEAL,True)
  t(350,435,f"Sample: s={b['state']}   a={acts[b['action']]}   s'={b['next_state']}   P={b['selected_probability']:.3f}",22)
  t(350,474,f"Target = mean reward + gamma x max Q(next state) = {b['target']:.4f}",21)
  t(350,513,f"Q(new) = {b['q_before']:.4f} + 0.1 x ({b['target']:.4f} - {b['q_before']:.4f})",23)
  t(350,556,f"Q: {b['q_before']:.4f}  ->  {b['q_after']:.4f}",30,GOLD,True)
 elif scene==0:
  t(350,404,'1. Observe one real transition.',28);t(350,451,'2. Update Q and the learned model.',28);t(350,498,'3. Reuse the model for 20 extra Q updates.',28);t(350,552,'These are samples, not 20 robot movements.',25,GOLD,True)
 elif scene==1:
  t(350,404,'The robot executes Left once.',28);t(350,454,'Next state is observed; reward is -1.',28);t(350,505,'The real Q update and count update happen first.',25);t(350,555,'Then the planning batch begins.',27,GOLD,True)
 elif scene==2:
  t(350,404,'Pick a remembered pair uniformly, with replacement.',26);t(350,452,'Sample its next state using normalized counts.',25);t(350,500,'Use that outcome\'s mean recorded reward.',26);t(350,552,'5 available pairs can produce 20 draws: repeats are normal.',23,GOLD,True)
 else:
  t(350,404,'20 / 20 backups completed for this real step.',28,TEAL,True);t(350,453,'The robot stayed at cell (4,4) during planning.',25);t(350,502,'Next: select and execute the next real action.',25);t(350,553,'Trace recording did not change actions or Q values.',23,GOLD,True)
 for k in range(20):
  xx=350+k*44;yy=626;done=(scene==5 or (scene==4 and k<=i));d.rounded_rectangle((xx,yy,xx+37,yy+29),radius=4,fill=TEAL if done else '#293a4b');d.text((xx+7,yy+5),str(k+1),font=font(15,True),fill='#10252a' if done else FG)
 t(35,681,'Recorded ST-Dyna execution | alpha=0.1, gamma=0.99, n_planning=20 | sampling before sequential Q updates',17,MUT)
 return im
segments=[];audio=[];params=None
for j in range(6):
 with wave.open(str(W/f'narration_{j}.wav'),'rb') as f:
  params=params or f.getparams();raw=f.readframes(f.getnframes());dur=f.getnframes()/f.getframerate();n=math.ceil(max(dur+.8,30 if j==4 else 0)*FPS);seconds=n/FPS
  raw+=b'\0'*int(round((seconds-dur)*f.getframerate()))*f.getsampwidth()*f.getnchannels();audio.append(raw);segments.append(n)
with wave.open(str(W/'narration_full.wav'),'wb') as f:
 f.setparams(params);f.writeframes(b''.join(audio))
writer=imageio_ffmpeg.write_frames(str(O/'Twenty_Model_Backups_Explained.mp4'),(1280,720),fps=FPS,codec='libx264',quality=7,pix_fmt_in='rgb24',pix_fmt_out='yuv420p',audio_path=str(W/'narration_full.wav'),audio_codec='aac',output_params=['-movflags','+faststart'])
writer.send(None)
for scene,n in enumerate(segments):
 cache={}
 for frame in range(n):
  i=min(19,int(frame/n*20)) if scene==4 else 0
  if i not in cache:cache[i]=np.asarray(draw(scene,i)).tobytes()
  writer.send(cache[i])
 print('Rendered scene',scene+1,flush=True)
writer.close();draw(3).save(W/'video_preview.png');draw(4,14).save(W/'backup15_preview.png');print('Video duration:',sum(segments)/FPS,'seconds',flush=True)
