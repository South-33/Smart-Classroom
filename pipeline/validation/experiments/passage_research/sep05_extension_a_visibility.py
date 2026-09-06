import cv2,json,pathlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path('output/experiments/passage_research'); MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'; sel=json.loads((ROOT/'sep05_extension_remote_selection.json').read_text(encoding='utf-8-sig'))
font=ImageFont.load_default(); cells=[]; stats=[]
for gi,g in enumerate(sel['groups'],19):
 s=g['sessions'][0]['session_id']; cap=cv2.VideoCapture(str(MEDIA/s/'camera_a.mp4')); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,n//2)); ok,f=cap.read(); cap.release()
 if not ok:f=np.zeros((540,960,3),np.uint8)
 gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); edge=cv2.Canny(gray,40,100)
 stats.append((gi,float(gray.mean()),float(gray.std()),float((edge>0).mean())))
 f=cv2.resize(f,(320,180)); im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); c=Image.new('RGB',(320,205),'black'); c.paste(im,(0,25)); ImageDraw.Draw(c).text((5,5),f'G{gi:02d} A raw',fill='white',font=font); cells.append(c)
out=Image.new('RGB',(1280,1025),'black')
for i,c in enumerate(cells):out.paste(c,((i%4)*320,(i//4)*205))
p=ROOT/'sep05_extension_blind_review_sheets'/'all_groups_A_visibility.jpg';out.save(p,quality=92);print(p)
for x in stats:print('G%02d mean %.1f std %.1f edge %.4f'%x)
