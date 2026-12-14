"""Explicit derived association for a wrist/palm track exchange; raw data stays intact."""
import numpy as np


def resolve_right_wrist_exchange(positions, valid, labels):
    """Use wrist/elbow rigidity to identify confident RWristOut/CustomMarker7 exchanges.

    This is an estimated association, not a renaming or recovery of raw samples.
    Ambiguous rows retain their source identities. Missing masks follow the chosen
    source track, and the per-frame source-column map makes every choice auditable.
    """
    labels=[str(label).rsplit(':',1)[-1] for label in labels]
    output=np.array(positions,copy=True);mask=np.array(valid,copy=True)
    sources=np.broadcast_to(np.arange(len(labels)),mask.shape).copy()
    required=('RWristIn','RElbowOut','RWristOut','CustomMarker7')
    if not all(labels.count(name)==1 for name in required):
        return output,mask,sources,{'enabled':False,'reason':'required named tracks absent or ambiguous'}
    anchors=[labels.index(name) for name in required[:2]]
    original,alternate=[labels.index(name) for name in required[2:]]
    distances=np.linalg.norm(positions[:,anchors,None]-positions[:,None,[original,alternate]],axis=-1)
    available=valid[:,anchors,None]&valid[:,None,[original,alternate]]
    distances=np.where(available,distances,np.nan)
    good=available[:,:,0].all(axis=1)
    if good.sum()<30:
        return output,mask,sources,{'enabled':False,'reason':'insufficient source wrist reference'}
    reference=np.nanmedian(distances[good,:,0],axis=0)
    errors=np.sqrt(np.mean((distances-reference[None,:,None])**2,axis=1))
    cost=np.where(np.isfinite(errors),errors,np.inf)
    swapped=(cost[:,1]<.015)&(cost[:,0]>cost[:,1]+.015)
    for destination,source in ((original,alternate),(alternate,original)):
        output[swapped,destination]=positions[swapped,source]
        mask[swapped,destination]=valid[swapped,source]
        sources[swapped,destination]=source
    transitions=np.diff(np.r_[False,swapped,False].astype(int))
    ranges=[[int(a),int(b-1)] for a,b in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1))]
    report={'enabled':True,'method':'Derived wrist/palm exchange from two-anchor forearm distance consistency',
        'candidate_tracks':['RWristOut','CustomMarker7'],'anchors':list(required[:2]),
        'reference_distances_m':reference.tolist(),'selected_frame_ranges':ranges,
        'selected_frames':int(swapped.sum()),'selection_maximum_rms_m':.015,'selection_improvement_m':.015,
        'raw_positions_labels_and_masks_changed':False,'motion_lag_applied_s':0.,
        'scope':'Confident geometric association estimate; ambiguous rows retain original source identity'}
    return output,mask,sources,report
