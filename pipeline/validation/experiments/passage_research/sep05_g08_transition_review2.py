import cv2, json, pathlib, datetime as dt, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=pathlib.Path('output/experiments/passage_research')
MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'
screen=json.loads((ROOT/'sep05_blind_motion_screen.json').read_text())
G='b8661802e7b04b738b84f88232037adf'
rs=[r for r in screen['records'] if r.get('group_id')==G and not r.get('background')]
# cache frames by session/index
caps={}
def get_frame(sid, idx, cam):
    key=(sid,cam)
    if key not in caps:
        caps[key]=cv2.VideoCapture(str(MEDIA/sid/f'camera_{cam.lower()}.mp4'))
    c=caps[key]; c.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok,f=c.read()
    if not ok: return np.zeros((540,960,3),np.uint8)
    return f
start=dt.datetime.fromisoformat('2026-09-05T09:08:26+00:00')
times=[start+dt.timedelta(seconds=.4*i) for i in range(10)]
font=ImageFont.load_default()
cells=[]
for t in times:
    r=min(rs,key=lambda x:abs((dt.datetime.fromisoformat(x['wall_time'])-t).total_seconds()))
    A=get_frame(r['session_id'],r['video_index'],'A'); B=get_frame(r['session_id'],r['video_index'],'B')
    # Resize full frames, preserving enough doorway context
    A=cv2.resize(A,(320,180)); B=cv2.resize(B,(320,180))
    pair=np.concatenate([A,B],axis=1)
    pair=cv2.cvtColor(pair,cv2.COLOR_BGR2RGB)
    im=Image.fromarray(pair)
    canvas=Image.new('RGB',(640,205),'black'); canvas.paste(im,(0,25))
    d=ImageDraw.Draw(canvas); d.text((5,5),dt.datetime.fromisoformat(r['wall_time']).strftime('%H:%M:%S.%f')[:12]+' '+r['session_id']+'#'+str(r['video_index']),fill='white',font=font)
    d.text((5,28),'A INSIDE',fill='white',font=font); d.text((325,28),'B OUTSIDE',fill='white',font=font)
    cells.append(canvas)
out=Image.new('RGB',(1280,1025),'black')
for i,c in enumerate(cells): out.paste(c,((i%2)*640,(i//2)*205))
p=ROOT/'sep05_blind_review_sheets'/'G08_transition_090826_090830.jpg'; out.save(p,quality=92)
for c in caps.values(): c.release()
print(p)


