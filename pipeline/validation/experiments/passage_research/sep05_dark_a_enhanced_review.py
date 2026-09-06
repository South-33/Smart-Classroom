import cv2, json, pathlib, datetime as dt, numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path('output/experiments/passage_research'); MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'
screen=json.loads((ROOT/'sep05_blind_motion_screen.json').read_text())['records']
# original plan group ids, target G09-G12
plan=json.loads((ROOT/'sep05_fresh_real_holdout_v1_plan.json').read_text(encoding='utf-8-sig'))
groups=plan['selection']['event_group_ids'][8:12]
font=ImageFont.load_default()
for gi,g in enumerate(groups,9):
    rs=[r for r in screen if r.get('group_id')==g and not r.get('background')]
    # pick B-motion local maxima, >= 8s apart plus first/last
    order=sorted(rs,key=lambda r:r['score_b'],reverse=True)
    chosen=[]
    for r in order:
        t=dt.datetime.fromisoformat(r['wall_time'])
        if all(abs((t-dt.datetime.fromisoformat(x['wall_time'])).total_seconds())>=2.0 for x in chosen):
            chosen.append(r)
        if len(chosen)>=8: break
    chosen=sorted(chosen,key=lambda r:r['wall_time'])
    cells=[]
    for r in chosen:
        sid=r['session_id']; idx=r['video_index']
        ims=[]
        for cam in ['a','b']:
            cap=cv2.VideoCapture(str(MEDIA/sid/f'camera_{cam}.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx)); ok,f=cap.read(); cap.release()
            if not ok: f=np.zeros((540,960,3),np.uint8)
            if cam=='a':
                # exposure recovery: LAB CLAHE + gamma lift; for review only
                lab=cv2.cvtColor(f,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab); l=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8)).apply(l); f=cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR)
                lut=np.array([min(255,round((i/255.0)**0.35*255)) for i in range(256)],dtype=np.uint8); f=cv2.LUT(f,lut)
            f=cv2.resize(f,(320,180)); ims.append(f)
        pair=cv2.cvtColor(np.concatenate(ims,axis=1),cv2.COLOR_BGR2RGB)
        im=Image.fromarray(pair); cell=Image.new('RGB',(640,210),'black'); cell.paste(im,(0,30)); d=ImageDraw.Draw(cell)
        d.text((4,4),f"G{gi:02d} {r['wall_time'][11:23]} {sid}#{idx}",fill='white',font=font); d.text((4,32),'A INSIDE enhanced',fill='white',font=font); d.text((324,32),'B OUTSIDE raw',fill='white',font=font); cells.append(cell)
    out=Image.new('RGB',(1280,840),'black')
    for i,c in enumerate(cells): out.paste(c,((i%2)*640,(i//2)*210))
    p=ROOT/'sep05_blind_review_sheets'/f'G{gi:02d}_A_enhanced.jpg'; out.save(p,quality=92); print(p)
