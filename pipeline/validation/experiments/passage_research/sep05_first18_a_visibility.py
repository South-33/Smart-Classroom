import cv2,json,pathlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path('output/experiments/passage_research'); MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'
recs=json.loads((ROOT/'sep05_blind_motion_screen.json').read_text())['records']; font=ImageFont.load_default(); cells=[]; stats=[]
for gi in range(1,19):
 rs=[r for r in recs if r.get('group_index')==gi or (r.get('group_index') is None and False)]
 # old records do not have group_index: derive order from first occurrence group ids
 if not rs:
  gids=[]
  for r in recs:
   if r.get('background'): continue
   if r['group_id'] not in gids:gids.append(r['group_id'])
  rs=[r for r in recs if r.get('group_id')==gids[gi-1] and not r.get('background')]
 r=rs[len(rs)//2]; cap=cv2.VideoCapture(str(MEDIA/r['session_id']/'camera_a.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES,int(r['video_index'])); ok,f=cap.read(); cap.release()
 if not ok:f=np.zeros((540,960,3),np.uint8)
 gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); edge=cv2.Canny(gray,40,100); stats.append((gi,float(gray.mean()),float(gray.std()),float((edge>0).mean()),r['wall_time']))
 f=cv2.resize(f,(320,180)); im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); c=Image.new('RGB',(320,205),'black');c.paste(im,(0,25));ImageDraw.Draw(c).text((5,5),f'G{gi:02d} A raw',fill='white',font=font);cells.append(c)
out=Image.new('RGB',(1280,1025),'black')
for i,c in enumerate(cells):out.paste(c,((i%4)*320,(i//4)*205))
p=ROOT/'sep05_blind_review_sheets'/'first18_A_visibility.jpg';out.save(p,quality=92);print(p)
for x in stats:print('G%02d mean %.1f std %.1f edge %.4f %s'%x)
