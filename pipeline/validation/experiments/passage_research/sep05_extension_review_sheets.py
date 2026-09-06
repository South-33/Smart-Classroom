from __future__ import annotations
import cv2,json,pathlib,datetime as dt,numpy as np
ROOT=pathlib.Path('output/experiments/passage_research'); MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'; OUT=ROOT/'sep05_extension_blind_review_sheets'; OUT.mkdir(exist_ok=True)
rows=json.loads((ROOT/'sep05_extension_blind_motion_screen.json').read_text())['records']
OFF=(-1.0,0.0,1.0); PAIR_W,PAIR_H=480,135; LABEL=25

def ts(r): return dt.datetime.fromisoformat(r['wall_time']).timestamp()
def nearest(rs,t): return min(rs,key=lambda r:abs(ts(r)-t))
def enhance_a(f):
    lab=cv2.cvtColor(f,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab); l=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8)).apply(l); f=cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR)
    lut=np.array([min(255,round((i/255.0)**0.38*255)) for i in range(256)],np.uint8); return cv2.LUT(f,lut)
def frame(sid,idx,cam):
    c=cv2.VideoCapture(str(MEDIA/sid/f'camera_{cam}.mp4')); c.set(cv2.CAP_PROP_POS_FRAMES,int(idx)); ok,f=c.read(); c.release()
    if not ok:return np.zeros((PAIR_H,PAIR_W//2,3),np.uint8)
    if cam=='a':f=enhance_a(f)
    return cv2.resize(f,(PAIR_W//2,PAIR_H),interpolation=cv2.INTER_AREA)
def centers(rs):
    # 8 separated motion peaks
    pk=[]
    for r in sorted(rs,key=lambda x:x['score'],reverse=True):
        if all(abs(ts(r)-ts(q))>=2.0 for q in pk):pk.append(r)
        if len(pk)>=8:break
    # 4 uniform samples spanning the group
    times=np.linspace(ts(rs[0]),ts(rs[-1]),6)[1:-1]
    picks=pk+[nearest(rs,float(t)) for t in times]
    uniq={ (p['session_id'],p['video_index']):p for p in picks }
    return sorted(uniq.values(),key=lambda r:r['wall_time'])[:12]
for gi in range(19,39):
    rs=[r for r in rows if r['group_index']==gi]; cs=centers(rs)
    sheet=np.zeros((len(cs)*(PAIR_H+LABEL),len(OFF)*PAIR_W,3),np.uint8)
    for ri,c in enumerate(cs):
        y=ri*(PAIR_H+LABEL); label=f"G{gi:02d} {c['wall_time'][11:23]} UTC {c['session_id']}#{c['video_index']}"
        cv2.putText(sheet,label,(5,y+18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
        for oi,off in enumerate(OFF):
            r=nearest(rs,ts(c)+off); a=frame(r['session_id'],r['video_index'],'a'); b=frame(r['session_id'],r['video_index'],'b'); pair=np.hstack([a,b])
            cv2.putText(pair,'A IN enhanced',(4,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA); cv2.putText(pair,'B OUT raw',(PAIR_W//2+4,17),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA); cv2.putText(pair,f'{off:+.0f}s',(PAIR_W-35,17),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1,cv2.LINE_AA)
            sheet[y+LABEL:y+LABEL+PAIR_H,oi*PAIR_W:(oi+1)*PAIR_W]=pair
    p=OUT/f'G{gi:02d}.jpg'; cv2.imwrite(str(p),sheet,[int(cv2.IMWRITE_JPEG_QUALITY),91]); print(p)
