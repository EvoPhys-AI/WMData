"""Pose evidence without extrapolation or skipped failures."""
from bisect import bisect_left,bisect_right
import math
import numpy as np
from wmdata_operator_support.package import rows_for
from wmdata_qc_review.common import pose9_to_matrix
def edges(reader, stream, ts, c, explicit=None, *, backend="cpu"):
    matches=[s for s in reader.streams if s['schema_id']=='camera_pose/pose9@v1'
             and s['trajectory_index']==stream['trajectory_index']
             and s.get('camera_frame_id')==stream.get('camera_frame_id')
             and (explicit is None or s['stream_id']==explicit)]
    if len(matches)>1 or (explicit is not None and len(matches)!=1):
        raise ValueError('Pose binding is ambiguous or selected pose is missing')
    edges=[None]*len(ts); speeds=[None]*len(ts)
    if not matches:
        return edges,speeds,None,'no_same_camera_pose'
    pose=matches[0]; rows=rows_for(reader,pose); pt=[r['timestamp_ns'] for r in rows]
    if len(pt)<2:
        return edges,speeds,pose['stream_id'],'insufficient_pose_samples'
    if backend == 'cuda':
        from .pose_static_cuda import compute
        result, speeds = compute(rows, pt, ts, c)
        return result, speeds, pose['stream_id'], 'assessed_without_extrapolation'
    if backend != 'cpu':
        raise ValueError('backend must be cpu or cuda')
    delta=np.diff(pt); limit=max(c['continuity_floor_ms']*1e6,float(np.median(delta))*c['gap_factor'])
    transforms=[]
    for row in rows:
        if row['status'] not in ('valid','fail'):
            raise ValueError('Invalid pose status')
        transforms.append(pose9_to_matrix(row['pose9']) if row['status']=='valid' else None)
    velocity=[None]*len(rows)
    for j in range(1,len(rows)):
        a,b=transforms[j-1],transforms[j]
        if a is None or b is None or pt[j]-pt[j-1]>limit:
            continue
        seconds=(pt[j]-pt[j-1])/1e9
        angle=math.degrees(math.acos(float(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))))
        velocity[j]=(angle/seconds,float(np.linalg.norm(b[:3,3]-a[:3,3]))/seconds)
    for i in range(1,len(ts)):
        if ts[i-1]<pt[0] or ts[i]>pt[-1]:
            continue
        # Every overlapping pose edge must be valid; nearest endpoints could hide a failure or motion burst.
        first=bisect_right(pt,ts[i-1]); last=bisect_left(pt,ts[i])
        chosen=velocity[first:last+1]
        if not chosen or any(v is None for v in chosen):
            continue
        rotation=max(v[0] for v in chosen); translation=max(v[1] for v in chosen)
        speeds[i]=dict(rotation_deg_s=rotation,translation_m_s=translation)
        edges[i]=rotation<=c['pose_rotation_deg_s'] and translation<=c['pose_translation_m_s']
    return edges,speeds,pose['stream_id'],'assessed_without_extrapolation'
