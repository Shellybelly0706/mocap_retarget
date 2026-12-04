"""Display recorded marker centres without filling missing source samples."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np


class RawMarkerLayer:
    def __init__(self,names,positions,*,prefix='paired_raw_marker',head_semantics=None):
        self.names=list(names)
        self.positions=np.asarray(positions)
        if self.positions.ndim!=3 or self.positions.shape[1:]!=(len(names),3):
            raise ValueError('Raw marker names and XYZ frame dimensions disagree')
        self.prefix=prefix
        self.head_semantics=head_semantics

    def add_to_xml(self,xml):
        world=xml.find('worldbody')
        for marker in range(len(self.names)):
            name=f'{self.prefix}_{marker:03d}'
            body=ET.SubElement(world,'body',name=name,mocap='true')
            ET.SubElement(body,'geom',name=name,type='sphere',size='.005',
                          rgba='1 .55 .15 1',group='3',contype='0',conaffinity='0')

    def bind(self,model,data):
        self.model,self.data=model,data
        self.ids=[(int(model.body(f'{self.prefix}_{i:03d}').mocapid[0]),
                   model.geom(f'{self.prefix}_{i:03d}').id) for i in range(len(self.names))]

    def set_frame(self,frame):
        if not 0<=frame<len(self.positions):raise IndexError(frame)
        for marker,(body,geom) in enumerate(self.ids):
            point=self.positions[frame,marker]
            observed=bool(np.isfinite(point).all())
            if observed:self.data.mocap_pos[body]=point
            self.model.geom_rgba[geom,3]=float(observed)

    def add_head_labels(self,scene,frame):
        """Show corrected meaning plus original source identity when reassigned."""
        import mujoco
        if self.head_semantics is not None:
            from utils.recording.head_marker_semantics import HEAD_ROLES
            labels=[]
            for role,source in zip(HEAD_ROLES,self.head_semantics.source_indices[frame]):
                original=self.names[int(source)]
                label=role if original==role else f'{role} [src:{original}]'
                labels.append((label,self.positions[frame,int(source)]))
        else:labels=[(name,point) for name,point in zip(self.names,self.positions[frame]) if name in {'HeadTop','HeadFront','HeadSide'}]
        for name,point in labels:
            if not np.isfinite(point).all():
                continue
            if scene.ngeom>=scene.maxgeom:raise ValueError('No room for raw marker labels')
            geom=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_LABEL,np.zeros(3),
                               point+np.array([0,0,.025]),np.eye(3).ravel(),
                               np.array([1.,.75,.3,1.],dtype=np.float32))
            geom.category=mujoco.mjtCatBit.mjCAT_DECOR
            geom.label=name
            scene.ngeom+=1
