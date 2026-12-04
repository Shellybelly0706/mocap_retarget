"""Conservative head-marker meaning assignment from geometry and Neon axes.

Source track identities and XYZ coordinates are never changed. Only a separate
per-frame anatomical association is updated when the geometry is unambiguous.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

HEAD_ROLES=('HeadTop','HeadFront','HeadSide')


@dataclass(frozen=True)
class HeadMarkerSemantics:
    source_names: tuple
    source_indices: np.ndarray
    positions: np.ndarray
    geometry_confirmed: np.ndarray

    def to_dict(self,source_frames=None,timestamps_ns=None):
        events=[];previous=None
        for frame,indices in enumerate(self.source_indices):
            if previous is None or not np.array_equal(indices,previous):
                event={'playback_frame':frame,'geometry_confirmed':bool(self.geometry_confirmed[frame]),
                       'roles_to_original_tracks':{role:self.source_names[int(i)] for role,i in zip(HEAD_ROLES,indices)}}
                if source_frames is not None:event['neon_source_frame']=int(source_frames[frame])
                if timestamps_ns is not None:event['timestamp_ns']=int(timestamps_ns[frame])
                events.append(event);previous=indices
        original=np.array([self.source_names.index(role) for role in HEAD_ROLES])
        return {'policy':'Top from known Z-up mocap gravity; forehead/side from horizontal Neon forward/right; change meanings only with clear geometric margins',
                'source_xyz_modified':False,'original_track_identities_modified':False,
                'roles':HEAD_ROLES,'original_source_names':self.source_names,
                'role_source_column_indices_per_frame':self.source_indices.tolist(),
                'geometry_confirmed_per_frame':self.geometry_confirmed.tolist(),
                'reassociated_frames':int(np.any(self.source_indices!=original,axis=1).sum()),
                'association_events':events,
                'limitations':'Conservative geometric association, not manual ground truth. Ambiguous frames retain the last association; gaps stay missing. No hand/body marker roles are inferred.'}

    def save(self,path,source_frames=None,timestamps_ns=None,provenance=None):
        data=self.to_dict(source_frames,timestamps_ns)
        if provenance is not None:data['provenance']=provenance
        Path(path).write_text(json.dumps(data,indent=2)+'\n')


def associate_head_markers(names,points,neon_rotations):
    names=tuple(names);points=np.asarray(points);rotations=np.asarray(neon_rotations)
    if not set(HEAD_ROLES)<=set(names):raise ValueError('Head marker association requires the three head source tracks')
    if points.ndim!=3 or points.shape[1:]!=(len(names),3) or rotations.shape!=(len(points),3,3):
        raise ValueError('Head marker association dimensions disagree')
    pool=np.array([names.index(name) for name in HEAD_ROLES],dtype=int)
    current=pool.copy();indices=np.empty((len(points),3),dtype=int)
    confirmed=np.zeros(len(points),dtype=bool)
    for frame in range(len(points)):
        available=pool[np.isfinite(points[frame,pool]).all(axis=1)]
        proposed=None
        if len(available)>=2 and np.isfinite(rotations[frame]).all():
            xyz=points[frame,available]
            distances=np.linalg.norm(xyz[:,None]-xyz[None],axis=-1)
            pair=distances[np.triu_indices(len(xyz),1)]
            # Only points consistent with a small physical head constellation.
            if np.all((pair>.025)&(pair<.30)):
                # HeadTop is physically highest in this upright collection.
                # Remove pitch before comparing forehead/right-side positions.
                forward=rotations[frame,:,1].copy();forward[2]=0
                length=np.linalg.norm(forward)
                if length<.25:
                    indices[frame]=current
                    continue
                forward/=length;up=np.array([0.,0.,1.]);right=np.cross(forward,up)
                local=xyz@np.column_stack([right,forward,up])
                order=np.argsort(local[:,2]);top=int(order[-1])
                if local[top,2]-local[order[-2],2]>.025:
                    other=[i for i in range(len(available)) if i!=top]
                    if len(other)==2:
                        front=max(other,key=lambda i:local[i,1]);side=next(i for i in other if i!=front)
                        if local[front,1]-local[side,1]>.05 and local[side,0]-local[front,0]>.015:
                            proposed=np.array([available[top],available[front],available[side]])
                    else:
                        j=other[0];delta=local[j]-local[top]
                        missing=next(i for i in pool if i not in available)
                        if delta[1]>.04 and abs(delta[0])<.07:
                            proposed=np.array([available[top],available[j],missing])
                        elif delta[0]>.03 and delta[1]<.03:
                            proposed=np.array([available[top],missing,available[j]])
        if proposed is not None:
            current=proposed;confirmed[frame]=True
        indices[frame]=current
    positions=np.take_along_axis(points,indices[:,:,None],axis=1)
    return HeadMarkerSemantics(names,indices,positions,confirmed)
