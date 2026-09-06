from __future__ import annotations
import argparse, json
from pathlib import Path
from datetime import datetime
import cv2, numpy as np

OFFSETS=(-1.0,-0.5,0.0,0.5,1.0)
CELL_W,CELL_H=384,108
LABEL_H=30
ROWS_PER_SHEET=8

def dt(s): return datetime.fromisoformat(s)

def nearest_record(records, target):
    return min(records, key=lambda r: abs(dt(r['wall_time']).timestamp()-target))

def frame_for(media:Path, rec:dict, slot:str):
    cap=cv2.VideoCapture(str(media/rec['session_id']/f"camera_{slot}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(rec['video_index']))
    ok,frame=cap.read(); cap.release()
    if not ok or frame is None:
        return np.zeros((CELL_H,CELL_W//2,3),np.uint8)
    return cv2.resize(frame,(CELL_W//2,CELL_H),interpolation=cv2.INTER_AREA)

def paired_cell(media:Path, records:list[dict], center:dict, offset:float):
    target=dt(center['wall_time']).timestamp()+offset
    rec=nearest_record(records,target)
    a=frame_for(media,rec,'a'); b=frame_for(media,rec,'b')
    pair=np.hstack([a,b])
    cv2.putText(pair,'A IN',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(pair,'B OUT',(CELL_W//2+5,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(pair,f'{offset:+.1f}s',(CELL_W-55,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
    return pair

def pick_peaks(rows,k,sep):
    chosen=[]
    for r in sorted(rows,key=lambda x:x['score'],reverse=True):
        ts=dt(r['wall_time']).timestamp()
        if all(abs(ts-dt(x['wall_time']).timestamp())>=sep for x in chosen): chosen.append(r)
        if len(chosen)>=k: break
    return sorted(chosen,key=lambda x:x['wall_time'])

def build(name,records,peaks,media,outdir):
    for part,start in enumerate(range(0,len(peaks),ROWS_PER_SHEET),1):
        subset=peaks[start:start+ROWS_PER_SHEET]
        sheet=np.zeros((len(subset)*(CELL_H+LABEL_H), len(OFFSETS)*CELL_W,3),np.uint8)
        for ri,p in enumerate(subset):
            y=ri*(CELL_H+LABEL_H)
            label=f"{name}  {p['wall_time'][11:23]} UTC  center {p['session_id']}#{p['sample_index']}"
            cv2.putText(sheet,label,(8,y+21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            group_rows=records
            for oi,off in enumerate(OFFSETS):
                cell=paired_cell(media,group_rows,p,off)
                sheet[y+LABEL_H:y+LABEL_H+CELL_H,oi*CELL_W:(oi+1)*CELL_W]=cell
        path=outdir/f'{name}_part{part}.jpg'; cv2.imwrite(str(path),sheet,[int(cv2.IMWRITE_JPEG_QUALITY),90]); print(path)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--screen',type=Path,required=True); ap.add_argument('--plan',type=Path,required=True); ap.add_argument('--media',type=Path,required=True); ap.add_argument('--outdir',type=Path,required=True); args=ap.parse_args()
    payload=json.loads(args.screen.read_text()); records=payload['records']; plan=json.loads(args.plan.read_text(encoding='utf-8-sig')); args.outdir.mkdir(parents=True,exist_ok=True)
    for i,gid in enumerate(plan['selection']['event_group_ids'],1):
        rows=[r for r in records if r['group_id']==gid]
        peaks=pick_peaks(rows,16,1.25)
        build(f'G{i:02d}',rows,peaks,args.media,args.outdir)
    for i,sid in enumerate(plan['selection']['background_session_ids'],1):
        rows=[r for r in records if r['session_id']==sid]
        peaks=pick_peaks(rows,12,5.0)
        build(f'BG{i:02d}',rows,peaks,args.media,args.outdir)
if __name__=='__main__': main()
