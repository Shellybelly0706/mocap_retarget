"""Generate printable Neon marker holders; reference CAD stays unchanged.

All geometric values are millimetres in the original CAD axes (+X wearer left).
This module is imported only by the explicit CAD workflow, not data loading.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import trimesh
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut, BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopAbs import TopAbs_SOLID, TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.StlAPI import StlAPI_Writer
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Dir, gp_Ax2, gp_Vec, gp_Trsf
from common.paths import ASSETS_DIR

SOURCE_STEP=ASSETS_DIR/'neon/cad/Neon_reference.STEP'
SOURCE_STEP_SHA256='b7d56357b94bee990ac9e3050119f395a2567ca16581b207d92f2b57b9308d4f'
PROFILE=json.loads((ASSETS_DIR/'neon/marker_holder/temple_profile.json').read_text())
TEMPLE=dict(x0=65.3041303423,x1=71.5501274837,y0=43.2834389257,y1=53.2826078743)
X0,X1=TEMPLE['x0']-.4,TEMPLE['x1']+.4
Y0,Y1=TEMPLE['y0']-.4,TEMPLE['y1']+.4
MID=(Y0+Y1)/2
LOW,HIGH=Y0-2.6,Y1+2.6
PAD_X=79.
TRUSS_THICKNESS=3.
MARKERS=[('A',48.,-18.,0.),('B',20.,-42.,0.),('C',40.,-81.,0.),('D',57.,-56.,12.)]
INNER_WALL=3.
BODY_INNER_X=X0-INNER_WALL
BODY_OUTER_X=75.8
JAW_PLATE_X=77.
ARM_BACK_X=79.
STROKE=JAW_PLATE_X-BODY_OUTER_X
SCREWS=[(56.2,-28.),(38.6,-52.)]
PILOT_DIAMETER=2.
CLAMP_PILOT_DEPTH=6.3
JAW_PILOT_DEPTH=5.5
# Major diameter, clearance bore, counterbore, assumed socket-head height.
# Head dimensions are design allowances, not published OptiTrack dimensions.
MARKER_SCREWS={'m3':(3.,3.4,6.2,3.),'m4':(4.,4.5,8.,4.)}


def box(x,y,z,dx,dy,dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x,y,z),dx,dy,dz).Shape()

def cylinder(p,d,r,h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p),gp_Dir(*d)),r,h).Shape()

def fuse(a,b):
    op=BRepAlgoAPI_Fuse(a,b);op.Build()
    if not op.IsDone(): raise RuntimeError('Fuse failed')
    return op.Shape()

def cut(a,b):
    op=BRepAlgoAPI_Cut(a,b);op.Build()
    if not op.IsDone(): raise RuntimeError('Cut failed')
    return op.Shape()

def prism(points, v):
    p=BRepBuilderAPI_MakePolygon()
    for xyz in points: p.Add(gp_Pnt(*xyz))
    p.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(p.Wire()).Face(),gp_Vec(*v)).Shape()

def capsule(a,b,width):
    # Capsule in the side plane, extruded outward. Flat lower face aids printing.
    a,b=np.array(a,float),np.array(b,float)
    delta=b-a;n=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)*width/2
    poly=[(PAD_X,*(a+n)),(PAD_X,*(b+n)),(PAD_X,*(b-n)),(PAD_X,*(a-n))]
    s=prism(poly,(TRUSS_THICKNESS,0,0))
    for yz in (a,b): s=fuse(s,cylinder((PAD_X,*yz),(1,0,0),width/2,TRUSS_THICKNESS))
    return s

def clean(s):
    u=ShapeUpgrade_UnifySameDomain(s,True,True,True);u.Build();return u.Shape()

def volume(s):
    p=GProp_GProps();BRepGProp.VolumeProperties_s(s,p);return p.Mass()

def solid_count(s):
    e=TopExp_Explorer(s,TopAbs_SOLID);n=0
    while e.More():n+=1;e.Next()
    return n

def validate(s,name):
    assert BRepCheck_Analyzer(s).IsValid(), name+' invalid'
    assert solid_count(s)==1,(name,'disconnected',solid_count(s))
    return {'volume_mm3':volume(s),'solids':solid_count(s),'valid_brep':True}

def step(path,*shapes):
    w=STEPControl_Writer()
    for s in shapes:w.Transfer(s,STEPControl_AsIs)
    assert w.Write(str(path))==IFSelect_RetDone

def stl(path,s):
    BRepMesh_IncrementalMesh(s,.07,False,.15,True).Perform()
    w=StlAPI_Writer();w.ASCIIMode=False;assert w.Write(s,str(path))

def at_z(z):
    zs=np.array([p['z'] for p in PROFILE])
    return {k:float(np.interp(z,zs,[p[k] for p in PROFILE])) for k in ['xmin','xmax','ymin','ymax']}

def profile_loft(zmin,zmax,limits,r=0.):
    zs=[zmin]+[p['z'] for p in PROFILE if zmin<p['z']<zmax]+[zmax]
    loft=BRepOffsetAPI_ThruSections(True,False,1e-6)
    loft.SetMaxDegree(3)
    for z in zs:
        x0,x1,y0,y1=limits(at_z(z))
        poly=BRepBuilderAPI_MakePolygon()
        for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]:poly.Add(gp_Pnt(x,y,z))
        poly.Close();loft.AddWire(poly.Wire())
    loft.Build();assert loft.IsDone()
    s=loft.Shape()
    if r:
        f=BRepFilletAPI_MakeFillet(s);edges=TopExp_Explorer(s,TopAbs_EDGE)
        n=0
        while edges.More():
            edge=TopoDS.Edge_s(edges.Current());c=BRepAdaptor_Curve(edge)
            a=c.Value(c.FirstParameter());b=c.Value(c.LastParameter())
            if abs(a.X()-b.X())>1.5 and abs(a.Y()-b.Y())<1e-6 and abs(a.Z()-b.Z())<1e-6:
                f.Add(r,edge);n+=1
            edges.Next()
        if n:
            f.Build();assert f.IsDone(),'Profile end-edge fillet failed';s=f.Shape()
    return s

def rounded_box(x,y,z,dx,dy,dz,r):
    s=box(x,y,z,dx,dy,dz)
    fillet=BRepFilletAPI_MakeFillet(s)
    e=TopExp_Explorer(s,TopAbs_EDGE)
    while e.More():
        edge=TopoDS.Edge_s(e.Current());c=BRepAdaptor_Curve(edge)
        a=c.Value(c.FirstParameter());b=c.Value(c.LastParameter())
        if abs(a.X()-b.X())>dx-.0001 and abs(a.Y()-b.Y())<1e-7 and abs(a.Z()-b.Z())<1e-7:
            fillet.Add(r,edge)
        e.Next()
    fillet.Build()
    assert fillet.IsDone()
    return fillet.Shape()

def build(zmin=-58.,zmax=-22.,include_arm=True,marker_interface="glue"):
    screws=SCREWS if include_arm else [(56.2,(zmin+zmax)/2),(38.6,(zmin+zmax)/2)]
    outer=lambda p:(p['xmin']-.4-INNER_WALL,BODY_OUTER_X,p['ymin']-.4-2.6,p['ymax']+.4+2.6)
    channel=lambda p:(p['xmin']-.4,100.,p['ymin']-.4,p['ymax']+.4)
    body=profile_loft(zmin,zmax,outer,.8)
    cavity=profile_loft(zmin-1,zmax+1,channel)
    # C opening faces OUTWARD (+X). Continuous inboard wall has no fasteners.
    body=cut(body,cavity)
    jaw=profile_loft(zmin,zmax,lambda p:(JAW_PLATE_X,79.,p['ymin']-.4-2.6,p['ymax']+.4+2.6),.8)
    pad=profile_loft(zmin,zmax,lambda p:(p['xmax']+.4,JAW_PLATE_X+.1,p['ymin']-.1,p['ymax']+.1),.6)
    jaw=fuse(jaw,pad)
    for y,z in screws:
        # Bosses only occupy the OUTBOARD portion, away from the head-facing wall.
        body=fuse(body,cylinder((68.,y,z),(1,0,0),3.5,BODY_OUTER_X-68.))
        jaw=fuse(jaw,cylinder((JAW_PLATE_X,y,z),(1,0,0),3.5,2.))
    # Restore the complete jaw channel after adding the outboard bosses.
    body=cut(body,cavity)
    # IMPORTANT: all through-bores cut AFTER every boss/rail has been united.
    for y,z in screws:
        hole=cylinder((67.,y,z),(1,0,0),1.2,16.)
        # Blind receiving hole: allow maximum bolt travel plus 0.5 mm at its tip.
        body=cut(body,cylinder((BODY_OUTER_X-CLAMP_PILOT_DEPTH,y,z),
                                       (1,0,0),PILOT_DIAMETER/2,CLAMP_PILOT_DEPTH+.1))
        jaw=cut(jaw,hole)
    if not include_arm:return clean(body),clean(jaw),screws
    # Single rounded plate silhouette: no intersecting ribs or accidental sliver gaps.
    positions=[(y,z) for _,y,z,_ in MARKERS]
    arm=prism([(79.,y,z) for y,z in positions],(3.,0,0))
    for i,a in enumerate(positions):
        arm=fuse(arm,capsule(a,positions[(i+1)%4],12.))
    # Two generous rounded windows, separated from screws and pads by solid webs.
    for y,z,dy,dz in [(23.,-55.,10.,21.),(40.,-72.,10.,12.)]:
        arm=cut(arm,rounded_box(78.,y,z,6.,dy,dz,4.))
    for _,y,z,rise in MARKERS:
        if marker_interface == "glue":
            arm=fuse(arm,cylinder((79.,y,z),(1,0,0),6.,4.+rise))
            arm=cut(arm,cylinder((82.65+rise,y,z),(1,0,0),5.2,.6))
        else:
            # OptiTrack markers have female sockets. Metal screws enter from
            # the rear; the printed carrier has clearance bores, not threads.
            major,clearance,head_diameter,head_height = MARKER_SCREWS[marker_interface]
            face=86.+rise
            seat=82.+rise
            arm=fuse(arm,cylinder((79.,y,z),(1,0,0),6.,7.+rise))
            arm=cut(arm,cylinder((78.9,y,z),(1,0,0),clearance/2,face-78.8))
            arm=cut(arm,cylinder((78.9,y,z),(1,0,0),head_diameter/2,seat-78.9))
    # Dedicated round access to the two clamp screw heads keeps them adjustable
    # with the marker arm fitted. No nut slots, hairline gaps or triangular holes.
    for y,z in screws:
        arm=fuse(arm,cylinder((79.,y,z),(1,0,0),4.,3.))
        arm=cut(arm,cylinder((78.,y,z),(1,0,0),2.6,6.))
    for z,edge_z in [(-30.,zmax),(-50.,zmin)]:
        hole=cylinder((73.,46.,z),(1,0,0),1.2,12.)
        jaw=cut(jaw,cylinder((79.-JAW_PILOT_DEPTH,46.,z),
                                     (1,0,0),PILOT_DIAMETER/2,JAW_PILOT_DEPTH+.1))
        arm=cut(arm,hole)
    return clean(body),clean(jaw),clean(arm),screws

def shifted(s,dx):
    t=gp_Trsf();t.SetTranslation(gp_Vec(dx,0,0));return BRepBuilderAPI_Transform(s,t,True).Shape()

def overlap(a,b):return abs(volume(BRepAlgoAPI_Common(a,b).Shape()))

def generate(output_dir, marker_interface="glue", source_step=None):
    """Export and validate one approved variant without changing reference assets."""
    output_dir=Path(output_dir)
    source_step=Path(source_step or SOURCE_STEP)
    if marker_interface not in ("glue","m3","m4"):
        raise ValueError("marker_interface must be glue, m3 or m4")
    if hashlib.sha256(source_step.read_bytes()).hexdigest()!=SOURCE_STEP_SHA256:
        raise ValueError("Neon reference STEP differs from the measured profile source")
    output_dir.mkdir(parents=True,exist_ok=True)
    body,jaw,arm,screws=build(marker_interface=marker_interface)
    fb,fj,fs=build(-44.,-36.,False)
    carrier_name="neon_pla_marker_arm" if marker_interface=="glue" else f"neon_{marker_interface}_marker_arm"
    parts={'neon_pla_C_saddle':body,'neon_pla_outside_jaw':jaw,carrier_name:arm,
           'neon_pla_fit_saddle':fb,'neon_pla_fit_jaw':fj}
    report={name:validate(s,name) for name,s in parts.items()}
    for name,s in parts.items():stl(output_dir/(name+'.stl'),s)
    assert overlap(body,jaw)<1e-6 and overlap(body,arm)<1e-6 and overlap(jaw,arm)<1e-6
    # Full intended adjustment travel must remain clear of the C-saddle.
    for stroke in [0.,.4,.8,1.0]:
        assert overlap(body,shifted(jaw,-stroke))<1e-6,('jaw travel blocked',stroke)
        assert overlap(body,shifted(arm,-stroke))<1e-6,('arm travel blocked',stroke)
    # Verify both full-length screw passages using the actual 2 mm screw shafts.
    screw_tests=[]
    for y,z in screws:
        shaft=cylinder((71.,y,z),(1,0,0),.8,8.)
        assert overlap(shaft,body)<1e-6
        for stroke in [0.,.8]:
            assert overlap(shifted(shaft,-stroke),shifted(jaw,-stroke))<1e-6
            assert overlap(shifted(shaft,-stroke),shifted(arm,-stroke))<1e-6
        head=cylinder((79.,y,z),(1,0,0),1.9,2.)
        assert overlap(head,arm)<1e-6,('clamp screw head obstructed by marker arm',y,z)
        screw_tests.append({'y':y,'z':z,'1.6_mm_probe_clear_through_aligned_pilot_and_clearance_holes':True})
    for z in [-30.,-50.]:
        shaft=cylinder((74.,46.,z),(1,0,0),.8,8.)
        assert overlap(shaft,jaw)<1e-6 and overlap(shaft,arm)<1e-6
    # Blind bottoms stay closed. These plugs would be empty with the old over-cut.
    for y,z in screws:
        plug=cylinder((68.2,y,z),(1,0,0),.7,1.0)
        assert abs(overlap(plug,body)-volume(plug))<1e-6,'Clamp pilot breaks through back'
    for z in [-30.,-50.]:
        plug=cylinder((72.1,46.,z),(1,0,0),.7,1.0)
        assert abs(overlap(plug,jaw)-volume(plug))<1e-6,'Jaw pilot breaks through contact face'
    reader=STEPControl_Reader();assert reader.ReadFile(str(source_step))==IFSelect_RetDone;reader.TransferRoots()
    e=TopExp_Explorer(reader.OneShape(),TopAbs_SOLID);i=0
    while e.More():
        if i==37:temple=e.Current();break
        e.Next();i+=1
    assert BRepCheck_Analyzer(temple).IsValid()
    for name,s in [('saddle',body),('jaw',jaw),('arm',arm)]:
        v=overlap(s,temple);assert v<1e-5,(name,'temple collision',v)
        report[name+'_temple_overlap_mm3']=v
    for y,z in screws:
        # Both clamping screw shafts are outside the temple height envelope.
        assert overlap(cylinder((70.2,y,z),(1,0,0),1.,8.),temple)<1e-6
    if marker_interface!="glue":
        major,clearance,head_diameter,head_height=MARKER_SCREWS[marker_interface]
        for _,y,z,rise in MARKERS:
            seat=82.+rise
            shaft=cylinder((seat,y,z),(1,0,0),major/2,6.)
            head=cylinder((seat-head_height,y,z),(1,0,0),(head_diameter-.7)/2,head_height)
            for metal in [shaft,head]:
                assert overlap(metal,arm)<1e-6,"Marker screw obstructed by carrier"
                assert overlap(metal,jaw)<1e-6,"Marker screw touches jaw"
                assert overlap(metal,body)<1e-6,"Marker screw touches saddle"
                assert overlap(metal,temple)<1e-6,"Marker screw touches glasses temple"
    step(output_dir/f'neon_holder_{marker_interface}.step',body,jaw,arm)
    report.update({'revision':'PLA profiled','marker_interface':marker_interface,'units':'mm','inner_screws':0,'clamping_screws':2,
      'arm_screws':2,'all_screws':'M2 x 8 mm, head outside; 2.0 mm blind pilot holes and 2.4 mm clearance holes',
      'nut_pockets':0,'nut_loading_slots':0,'pilot_hole_diameter_mm':PILOT_DIAMETER,'clearance_hole_diameter_mm':2.4,
      'clamp_pilot_depth_mm':CLAMP_PILOT_DEPTH,'jaw_pilot_depth_mm':JAW_PILOT_DEPTH,
      'pilot_bottom_clearance_mm':.5,'clamp_boss_closed_back_mm':1.5,'jaw_closed_contact_face_mm':1.55,
      'mechanism':'C-saddle and outward pressure jaw, two outside draw screws',
      'head_facing_x_min':BODY_INNER_X,'head_facing_wall_thickness_mm':INNER_WALL,
      'channel_ends_mm':{label:[at_z(z)['xmax']-at_z(z)['xmin']+.8,at_z(z)['ymax']-at_z(z)['ymin']+.8]
                         for label,z in [('front',-22.),('rear',-58.)]},
      'contact_geometry':'Smooth loft based on measured source-temple sections; local rectangular envelope with 0.4 mm axis clearance',
      'source_profile_sections':PROFILE,'local_profile_clearance_mm':.4,
      'nominal_jaw_stop_gap_mm':STROKE,'collision_checked_travel_mm':1.,
      'clamping_screw_centres_yz':screws,'screw_passage_checks':screw_tests,
      'pad_seat_diameter_mm':10.4 if marker_interface=='glue' else None,'pad_seat_recess_mm':.35 if marker_interface=='glue' else 0.,
      'estimated_solid_pla_mass_g':sum(volume(s) for s in [body,jaw,arm])*.00124,
      'marker_arm_deliberate_windows':2,'small_accidental_windows':0,'physical_grip_tested':False,'marker_base_neck_height_for_preview_only_mm':2. if marker_interface=='glue' else None,
       'marker_centres_display_only':[[((89.65 if marker_interface=="glue" else 90.75)+rise),y,z] for _,y,z,rise in MARKERS],
      'marker_diameter_preview_mm':10. if marker_interface=="glue" else 9.5,
      'marker_mount':({'type':'glued 10 mm flat base','locating_seat_diameter_mm':10.4,'seat_recess_mm':.35}
        if marker_interface=="glue" else {'type':'female-thread OptiTrack marker with rear metal screw',
        'thread':marker_interface.upper(),'clearance_bore_mm':MARKER_SCREWS[marker_interface][1],
        'rear_counterbore_mm':MARKER_SCREWS[marker_interface][2],
        'screw_length_mm':6.,'seat_to_marker_face_mm':4.,'nominal_projection_into_marker_mm':2.,
        'socket_depth_verified':False}),
      'limitations':'CAD clearance and screw paths verified; comfort, grip and camera visibility require physical test. Not a surveyed calibration.'})
    (output_dir/'dimensions_and_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print_dir=output_dir/'print_ready';print_dir.mkdir(exist_ok=True)
    # Saddle: inner flat face down. Jaws: outer flat face down. Arm: back face down.
    Rpos=np.array([[0,1,0],[0,0,1],[1,0,0.]])
    Rneg=np.array([[0,1,0],[0,0,-1],[-1,0,0.]])
    for name in parts:
        m=trimesh.load(output_dir/(name+'.stl'),process=True)
        R=Rneg if name.endswith('jaw') else Rpos
        T=np.eye(4);T[:3,:3]=R;m.apply_transform(T)
        lo,hi=m.bounds;m.apply_translation([-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2]])
        assert m.is_watertight and len(m.split())==1 and m.volume>0
        if name.endswith('marker_arm'):assert (2-m.euler_number)//2==(6 if marker_interface=='glue' else 10),'Unexpected small through-gaps'
        m.export(print_dir/(name+'.stl'))
    # Optional coupon with the requested 2.0 mm diameter and actual blind depths.
    coupon=box(0,0,0,20,10,8)
    for i,depth in enumerate([CLAMP_PILOT_DEPTH,JAW_PILOT_DEPTH]):
        coupon=cut(coupon,cylinder((5+10*i,4,8-depth),(0,0,1),PILOT_DIAMETER/2,depth+.1))
        for j in range(i+1):
            coupon=fuse(coupon,cylinder((5+10*i+(j-i/2)*1.8,8,7.9),(0,0,1),.45,.5))
    assert BRepCheck_Analyzer(coupon).IsValid()
    stl(print_dir/'M2_2mm_blind_pilot_test.stl',coupon)
    return report
