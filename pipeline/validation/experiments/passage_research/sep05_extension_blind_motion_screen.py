from __future__ import annotations
import cv2, json, pathlib, datetime as dt, numpy as np
ROOT=pathlib.Path('output/experiments/passage_research')
MEDIA=ROOT/'sep05_fresh_real_holdout_v1_media'
SEL=json.loads((ROOT/'sep05_extension_remote_selection.json').read_text(encoding='utf-8-sig'))
records=[]

def parse_timing(path):
    rows=[]
    with path.open('r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line: rows.append(json.loads(line))
    return rows

def small_gray(frame):
    g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    return cv2.resize(g,(160,90),interpolation=cv2.INTER_AREA)

for gi,g in enumerate(SEL['groups'],19):
    gid=g['event_group_id']
    for sess in g['sessions']:
        sid=sess['session_id']; sp=MEDIA/sid
        timing=parse_timing(sp/'timing.jsonl')
        ca=cv2.VideoCapture(str(sp/'camera_a.mp4')); cb=cv2.VideoCapture(str(sp/'camera_b.mp4'))
        n=min(int(ca.get(cv2.CAP_PROP_FRAME_COUNT)),int(cb.get(cv2.CAP_PROP_FRAME_COUNT)),len(timing))
        prev_a=prev_b=None
        started=dt.datetime.fromisoformat(sess['started_at'])
        for i in range(n):
            oka,a=ca.read(); okb,b=cb.read()
            if not oka or not okb: break
            ga=small_gray(a); gb=small_gray(b)
            if prev_a is None:
                sa=sb=0.0
            else:
                sa=float(np.mean(cv2.absdiff(ga,prev_a))/255.0)
                sb=float(np.mean(cv2.absdiff(gb,prev_b))/255.0)
            tr=timing[i]
            off_ms=tr.get('observed_wall_offset_ms')
            if off_ms is None:
                off_s=float(tr.get('encoded_at_seconds',i/max(ca.get(cv2.CAP_PROP_FPS),1)))
            else:
                off_s=float(off_ms)/1000.0
            wall=started+dt.timedelta(seconds=off_s)
            records.append({'group_index':gi,'group_id':gid,'session_id':sid,'sample_index':int(tr.get('sample_index',i)),'video_index':int(tr.get('video_index',i)),'wall_time':wall.isoformat(),'score_a':sa,'score_b':sb,'score':max(sa,sb)})
            prev_a,prev_b=ga,gb
        ca.release(); cb.release()
        print(gi,sid,'frames',n)
out={'schema_version':1,'inputs':'camera_a.mp4 + camera_b.mp4 + timing.jsonl + frozen extension selection only; manifests not read','selection_plan_sha256':'22cc8fb36a5462ac260c1f66465d0b476a2b6e240f0dd6b3b65177afe1dd134a','records':records}
p=ROOT/'sep05_extension_blind_motion_screen.json'; p.write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8')
print('saved',p,'records',len(records))
for gi in range(19,39):
    rs=[r for r in records if r['group_index']==gi]
    a=np.array([r['score_a'] for r in rs]); b=np.array([r['score_b'] for r in rs]); s=np.maximum(a,b)
    print(f'G{gi:02d} n={len(rs)} q90={np.quantile(s,.9):.4f} max={s.max():.4f} maxA={a.max():.4f} maxB={b.max():.4f}')
