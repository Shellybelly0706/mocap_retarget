#!/usr/bin/env python3
"""Show exact raw hand-marker names independently of SMPL-X finger fitting."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--frame',type=int,default=10);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from preprocessing.optitrack.csv import load_csv_export
    report=json.loads((a.result/'report.json').read_text());m=load_csv_export(Path(report['session'])/'mocap_aligned.csv')
    with np.load(a.result/'poses.npz') as z:
        names=list(z['raw_marker_names']);points=z['raw_markers'][a.frame].copy();native=int(z['source_video_frames'][a.frame]);stamp=int(z['timestamp_ns'][a.frame])
    bone_names=[n.rsplit(':',1)[-1] for n in m.bone_names];bones=m.bone_positions[a.frame]
    candidates=[i for i,n in enumerate(names) if n.startswith('Skeleton_Wen:') and ('CustomMarker' in n or n.rsplit(':',1)[-1] in ('HandIn','HandOut','RHandOut','LWristOut','RWristIn','RWristOut'))]
    if not np.isfinite(points[candidates]).all():raise ValueError('Choose an all-visible marker frame')
    wrists=np.array([bones[bone_names.index(s+'Hand')] for s in ('R','L')])
    cluster=np.linalg.norm(points[candidates,None]-wrists[None],axis=-1).argmin(axis=1)
    palette=plt.get_cmap('tab20');fig,axes=plt.subplots(2,2,figsize=(18,13),layout='constrained')
    fig.suptitle(f'Neon 3: raw hand marker names | aligned frame {a.frame} / video frame {native}\nAll labels start with Skeleton_Wen:  •  no SMPL-X finger fit used',fontsize=18,fontweight='bold')
    payload={'aligned_frame':a.frame,'source_video_frame':native,'timestamp_ns':stamp,'hands':{}}
    for row,side in enumerate(('R','L')):
        wrist=wrists[row];middle=bones[bone_names.index(side+'Middle1')]-wrist;y=middle/np.linalg.norm(middle)
        x=bones[bone_names.index(side+'Index1')]-bones[bone_names.index(side+'Pinky1')];x-=x@y*y;x/=np.linalg.norm(x);normal=np.cross(x,y)
        rotation=np.stack([x,y,normal],axis=1);local=(points-wrist)@rotation*100;local_bones=(bones-wrist)@rotation*100
        selected=[candidates[i] for i in np.flatnonzero(cluster==row)]
        payload['hands'][side]={'marker_names':[names[i] for i in selected],'raw_points_world_m':points[selected].tolist(),'cluster_policy':'Nearest exported Motive RHand/LHand wrist; no finger identities assigned'}
        segments=[]
        for finger in ('Thumb','Index','Middle','Ring','Pinky'):
            chain=[side+'Hand']+[side+finger+str(i) for i in (1,2,3)];segments.append([bone_names.index(n) for n in chain])
        for col,(dims,title) in enumerate((((0,1),'Back-of-hand projection'),((2,1),'Side projection'))):
            ax=axes[row,col];xy=local[:,dims];bj=local_bones[:,dims]
            for seg in segments:ax.plot(bj[seg,0],bj[seg,1],color='#c1c6cb',linewidth=3,zorder=1)
            ax.scatter([0],[0],s=75,c='#505c66',marker='x',zorder=3)
            ax.text(0,-2.1,'wrist',ha='center',color='#6b747b',fontsize=11)
            tip=bj[[seg[-1] for seg in segments]]
            for finger,t in zip(('Thumb','Index','Middle','Ring','Pinky'),tip):
                ax.annotate(finger,(t[0],t[1]),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9,color='#87929c')
            centre=float(np.median(xy[selected,0]));left=[i for i in selected if xy[i,0]<=centre];right=[i for i in selected if xy[i,0]>centre]
            low=min(float(xy[selected,1].min())-2.,-1.);high=max(float(xy[selected,1].max())+2.,float(tip[:,1].max())+2.)
            xmin=float(min(xy[selected,0].min(),tip[:,0].min()))-2.;xmax=float(max(xy[selected,0].max(),tip[:,0].max()))+2.
            for group,direction in ((left,-1),(right,1)):
                group=sorted(group,key=lambda i:xy[i,1]);ys=np.linspace(low,high,len(group))
                for i,label_y in zip(group,ys):
                    label=names[i].rsplit(':',1)[-1];is_custom=label.startswith('CustomMarker');number=int(label.removeprefix('CustomMarker')) if is_custom else 0
                    colour=tuple(np.array(palette((number-1)%20)[:3])*.7) if is_custom else '#324b65'
                    ax.scatter([xy[i,0]],[xy[i,1]],s=80,c=[colour],edgecolors='white',linewidths=.8,zorder=5,marker='o' if is_custom else 's')
                    tx=xmin-1. if direction<0 else xmax+1.
                    ax.annotate(label,(xy[i,0],xy[i,1]),xytext=(tx,label_y),ha='right' if direction<0 else 'left',va='center',fontsize=11,fontweight='bold',color=colour,
                        arrowprops={'arrowstyle':'-','color':colour,'lw':1.2},bbox={'facecolor':'white','alpha':.9,'edgecolor':'none','pad':1.5})
            ax.set_title(('RIGHT hand' if side=='R' else 'LEFT hand')+' — '+title,fontsize=15,pad=12)
            ax.set_xlim(xmin-11,xmax+11);ax.set_ylim(low-3,high+3);ax.set_aspect('equal',adjustable='box')
            ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.14);ax.set_axisbelow(True)
            ax.set_xlabel('Across hand (cm)' if col==0 else 'Depth from wrist plane (cm)',fontsize=11);ax.set_ylabel('Toward fingers (cm)',fontsize=11)
    fig.supxlabel('Coloured circles/squares: measured marker centres. Grey lines and finger names: exported Motive skeleton reference (estimated).\nMarker numbers are unchanged; missing labels such as CustomMarker9/12 are not invented.',fontsize=11)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160,facecolor='white');plt.close(fig)
    a.output.with_suffix('.json').write_text(json.dumps(payload,indent=2)+'\n');print(a.output)

if __name__=='__main__':main()
