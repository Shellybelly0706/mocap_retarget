"""MuJoCo controls for RoboKitchen's furniture, rail and decorative scissors.

Rail geometry and scissor interpolation are ported from the supplied
RoboKitchen/scripts/elmo_axes.py. All runtime state stays in memory.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import mujoco

A=1.72185
BOTTOM,TOP=-.39975,.59975
RADIUS=.4
WHEELBASE=.34
STRAIGHT=2*A
SIDE=TOP-BOTTOM
ARC=math.pi*RADIUS/2
LENGTH=2*STRAIGHT+2*SIDE+4*ARC

def track_point(distance):
    s=distance%LENGTH
    for index,length in enumerate([STRAIGHT,ARC,SIDE,ARC,STRAIGHT,ARC,SIDE,ARC]):
        if s<=length: break
        s-=length
    if index==0: return np.array([-A+s,TOP+RADIUS,2.56])
    if index==2: return np.array([A+RADIUS,TOP-s,2.56])
    if index==4: return np.array([A-s,BOTTOM-RADIUS,2.56])
    if index==6: return np.array([-A-RADIUS,BOTTOM+s,2.56])
    cx,cy,angle={1:(A,TOP,math.pi/2),3:(A,BOTTOM,0),
                 5:(-A,BOTTOM,-math.pi/2),7:(-A,TOP,-math.pi)}[index]
    angle-=s/RADIUS
    return np.array([cx+RADIUS*math.cos(angle),cy+RADIUS*math.sin(angle),2.56])

def rail_frame(distance):
    lo,hi=WHEELBASE/2,WHEELBASE
    for _ in range(24):
        half=(lo+hi)/2
        front,rear=track_point(distance+half),track_point(distance-half)
        if np.linalg.norm(front-rear)>WHEELBASE: hi=half
        else: lo=half
    tangent=front-rear
    frame=np.eye(4)
    frame[:3,:3]=Rotation.from_euler('z',math.atan2(tangent[1],tangent[0])).as_matrix()
    frame[:3,3]=(front+rear)/2
    return frame

def pose_matrix(pos,quat):
    matrix=np.eye(4);matrix[:3,3]=pos
    matrix[:3,:3]=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
    return matrix

def quat_wxyz(matrix):
    q=Rotation.from_matrix(matrix[:3,:3]).as_quat()
    return np.array([q[3],*q[:3]])

class KitchenController:
    def __init__(self,model,data,metadata=None):
        self.model,self.data=model,data
        self.info=metadata or json.loads((Path(__file__).parent/'conversion.json').read_text())
        self.furniture={p['name']:p for p in self.info['furniture']}
        self.axes={p['name']:p for p in self.info['external_axes']}
        self.rails={}
        self.lift_targets={}
        self.scissors=[]
        self.step_count=0
        self._paused_controls=data.ctrl.copy()
        for name,axes in self.axes.items():
            mid=int(model.body(axes['carriage_path']).mocapid[0])
            home=axes['rail_home_m']
            self.rails[name]=dict(position=home,target=home,speed=0.,blocked=False,
                                  mocap_id=mid,calibration=np.linalg.inv(rail_frame(home))@
                                  pose_matrix(data.mocap_pos[mid],data.mocap_quat[mid]),backoff=False)
            for part in axes.get('mujoco_scissor_frames',[]):
                rotations=Rotation.from_quat([[*part['q0'][1:],part['q0'][0]],
                                              [*part['q1'][1:],part['q1'][0]]])
                self.scissors.append((name,part,model.body(part['body']).id,Slerp([0,1],rotations)))
        self.sync_visuals()

    def pose_from_controls(self):
        """Apply edited actuator sliders as joint poses without advancing time."""
        changed=np.flatnonzero(np.abs(self.data.ctrl-self._paused_controls)>1e-10)
        if not len(changed): return False
        edited=set()
        for aid in changed:
            jid=int(self.model.actuator_trnid[aid,0])
            if jid<0: continue
            if int(self.model.jnt_type[jid]) not in [int(mujoco.mjtJoint.mjJNT_HINGE),int(mujoco.mjtJoint.mjJNT_SLIDE)]: continue
            value=float(self.data.ctrl[aid])
            if self.model.jnt_limited[jid]: value=float(np.clip(value,*self.model.jnt_range[jid]))
            self.data.qpos[self.model.jnt_qposadr[jid]]=value
            self.data.qvel[self.model.jnt_dofadr[jid]]=0.
            edited.add(self.model.joint(jid).name)
        for mimic in self.info['mimic_equalities']:
            if mimic['reference'] not in edited: continue
            reference=self.model.joint(mimic['reference'])
            follower=self.model.joint(mimic['joint'])
            self.data.qpos[follower.qposadr[0]]=mimic['offset']+mimic['multiplier']*self.data.qpos[reference.qposadr[0]]
            self.data.qvel[follower.dofadr[0]]=0.
        self._paused_controls[:]=self.data.ctrl
        self.sync_visuals()
        mujoco.mj_forward(self.model,self.data)
        return True

    def _target(self,joint,value):
        actuator=self.info['controls'][joint]['actuator']
        self.data.ctrl[self.model.actuator(actuator).id]=value

    def furniture_position(self,name,fraction):
        if not math.isfinite(fraction) or not 0<=fraction<=1: raise ValueError('Fraction must be in [0,1]')
        p=self.furniture[name]
        value=p['closed']+fraction*(p['open']-p['closed'])
        self._target(p['joint_path'],math.radians(value) if p['type']=='angular' else value)

    def gripper(self,name,fraction):
        if not 0<=fraction<=1: raise ValueError('Gripper fraction must be in [0,1]')
        self._target(f'/World/Robots/{name}/root_joint/joints/finger_joint',math.radians(35)*fraction)

    def lift(self,name,extension):
        lo,hi=self.axes[name]['lift_limits_m']
        if not math.isfinite(extension) or not lo<=extension<=hi: raise ValueError(f'Lift must be in [{lo},{hi}] m')
        self.lift_targets[name]=extension

    def rail(self,name,distance):
        if not math.isfinite(distance) or not 0<=distance<=LENGTH: raise ValueError(f'Rail must be in [0,{LENGTH}] m')
        self.rails[name].update(target=distance%LENGTH,backoff=False,blocked=False)

    def _advance_rails(self,dt):
        short={n:(s['target']-s['position']+LENGTH/2)%LENGTH-LENGTH/2 for n,s in self.rails.items()}
        if len(self.rails)==2:
            a,b=self.rails
            first,second=self.rails[a],self.rails[b]
            difference=(second['target']-first['target'])%LENGTH-(second['position']-first['position'])%LENGTH
            laps=round((short[a]+difference-short[b])/LENGTH)
            options=[(short[a]+k*LENGTH,short[b]+(k+laps)*LENGTH) for k in [0,-1,1]]
            short=dict(zip(self.rails,min(options,key=lambda o:abs(o[0])+abs(o[1]))))
        proposed={}
        for name,state in self.rails.items():
            error=short[name]
            desired=math.copysign(min(.12,math.sqrt(.5*abs(error))),error)
            speed=state['speed']+np.clip(desired-state['speed'],-.25*dt,.25*dt)
            distance=speed*dt
            if abs(distance)>=abs(error) and distance*error>=0: distance,speed=error,0.
            proposed[name]=[distance,speed]
            state['blocked']=False
        if len(self.rails)==2:
            a,b=self.rails
            ahead=(self.rails[b]['position']-self.rails[a]['position'])%LENGTH
            closing=proposed[a][0]-proposed[b][0]
            for side,gap in [(1,ahead-closing),(-1,LENGTH-ahead+closing)]:
                if gap<.70:
                    self.rails[a]['blocked']=proposed[a][0]*side>0
                    self.rails[b]['blocked']=proposed[b][0]*side<0
        for name,state in self.rails.items():
            if state['blocked']: state['speed']=0.
            else:
                delta,state['speed']=proposed[name]
                state['position']=(state['position']+delta)%LENGTH
            if not state['speed'] and abs(short[name])<1e-8: continue
            matrix=rail_frame(state['position'])@state['calibration']
            self.data.mocap_pos[state['mocap_id']]=matrix[:3,3]
            self.data.mocap_quat[state['mocap_id']]=quat_wxyz(matrix)

    def _contact_stop(self):
        for name,state in self.rails.items():
            if abs(state['speed'])<1e-5 or state['backoff']: continue
            prefix=f'/World/Robots/{name}/'
            for contact in self.data.contact:
                if contact.dist>-.002: continue
                names=[self.model.body(int(self.model.geom_bodyid[g])).name for g in contact.geom]
                arm=[n.startswith(prefix) and not any(w in n.lower() for w in ['finger','knuckle','robotiq']) for n in names]
                if any(arm) and not all(n.startswith(prefix) for n in names):
                    state.update(target=(state['position']-math.copysign(.03,state['speed']))%LENGTH,
                                 speed=0.,backoff=True)
                    break

    def sync_visuals(self):
        theta0,theta1=math.radians(7.846127510070823),math.radians(39.045269012451165)
        extensions={name:float(self.data.qpos[self.model.joint(a['lift_joint_path']).qposadr[0]])
                    for name,a in self.axes.items()}
        for name,part,bid,slerp in self.scissors:
            t=float(np.clip((extensions[name]-.21)/.30,0,1))
            theta=math.asin(math.sin(theta0)+t*(math.sin(theta1)-math.sin(theta0)))
            ty=(math.cos(theta)-math.cos(theta0))/(math.cos(theta1)-math.cos(theta0))
            tr=(theta-theta0)/(theta1-theta0)
            p0,p1=np.asarray(part['p0']),np.asarray(part['p1'])
            local=np.eye(4);local[:3,:3]=slerp([tr]).as_matrix()[0]
            local[:3,3]=p0+np.array([t,ty,t])*(p1-p0)
            matrix=np.asarray(part['parent_to_carriage'])@local
            self.model.body_pos[bid]=matrix[:3,3]
            self.model.body_quat[bid]=quat_wxyz(matrix)

    def step(self):
        dt=self.model.opt.timestep
        self._advance_rails(dt)
        for name,target in list(self.lift_targets.items()):
            joint=self.axes[name]['lift_joint_path']
            aid=self.model.actuator(self.info['controls'][joint]['actuator']).id
            self.data.ctrl[aid]+=np.clip(target-self.data.ctrl[aid],-.08*dt,.08*dt)
            if abs(self.data.ctrl[aid]-target)<1e-9: del self.lift_targets[name]
        mujoco.mj_step(self.model,self.data)
        self._contact_stop()
        self._paused_controls[:]=self.data.ctrl
        self.step_count+=1
        if self.step_count%10==0: self.sync_visuals()
