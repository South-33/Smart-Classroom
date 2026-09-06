import cv2,json,pathlib,datetime as dt,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path('output/experiments/passage_research'); MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'
rec=json.loads((ROOT/'sep05_blind_motion_screen.json').read_text())['records']; plan=json.loads((ROOT/'sep05_fresh_real_holdout_v1_plan.json').read_text(encoding='utf-8-sig'))
g=plan['selection']['event_group_ids'][0]; rs=[r for r in rec if r.get('group_id')==g and not r.get('background')]
start=dt.datetime.fromisoformat('2026-09-05T09:00:17.63+00:00'); times=[start+dt.timedelta(seconds=.5*i) for i in range(16)]
font=ImageFont.load_default(); cells=[]
for t in times:
 r=min(rs,key=lambda x:abs((dt.datetime.fromisoformat(x['wall_time'])-t).total_seconds())); ims=[]
 for cam in ['a','b']:
  cap=cv2.VideoCapture(str(MEDIA/r['session_id']/f'camera_{cam}.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES,int(r['video_index'])); ok,f=cap.read(); cap.release();
  if not ok: f=np.zeros((540,960,3),np.uint8)
  f=cv2.resize(f,(320,180)); ims.append(f)
 im=Image.fromarray(cv2.cvtColor(np.concatenate(ims,axis=1),cv2.COLOR_BGR2RGB)); cell=Image.new('RGB',(640,205),'black'); cell.paste(im,(0,25)); d=ImageDraw.Draw(cell); d.text((4,4),r['wall_time'][11:23]+' '+r['session_id']+'#'+str(r['video_index']),fill='white',font=font); d.text((4,27),'A INSIDE',fill='white',font=font); d.text((324,27),'B OUTSIDE',fill='white',font=font); cells.append(cell)
out=Image.new('RGB',(1280,1640),'black')
for i,c in enumerate(cells): out.paste(c,((i%2)*640,(i//2)*205))
p=ROOT/'sep05_blind_review_sheets'/'G01_boundary_start.jpg'; out.save(p,quality=92); print(p)
