# Neon left-temple marker holders

This guide describes the preserved printable prototypes. The current
`chi_testing` assembly is [Neon with markers](../assets/neon/README_neon_with_markers.md),
with 10 mm balls, 8.5 mm base-to-center offsets and an 8 mm gap from the hinge
axis to the front of the red clamp. Its XML and measured placement take
precedence over prototype preview dimensions and the nominal mounting region
listed below.

[Documentation index](README.md) · [CAD and printable assets](../assets/neon/marker_holder/README.md)

These are first-print prototypes for tracking the Neon glasses as a separate
OptiTrack rigid body. Four asymmetric marker positions stay on the wearer's
left to reduce crowding with the existing crown, forehead and right-head
markers. One pad is offset 12 mm out of the plane. Camera-view overlap still
needs testing with all head markers present.

## Versions and hardware

The clamp is common to all three versions: a C-saddle with a smooth 3 mm inner
wall and an outside pressure jaw. Two M2 x 8 mm screws draw the jaw inward;
two more attach the marker carrier. The requested M2 receiving holes are
straight 2.0 mm blind pilots in PLA, **6.3 mm** deep in the saddle and **5.5 mm**
in the jaw. Mating parts have 2.4 mm clearance holes. There are no nuts or
nut-loading slots. Whether 2 mm printed pilots grip the actual M2 screws is
printer-dependent; test the included coupon/fit pair before full assembly.

| Version | Marker hardware | Carrier bore | Rear head recess |
| --- | --- | --- | --- |
| Glue | Four 10 mm flat bases and suitable adhesive | 10.4 mm locating seats, 0.35 mm deep | None |
| M3 | Four matching M3 x 6 mm metal screws | 3.4 mm clearance | 6.2 mm diameter |
| M4 | Four matching M4 x 6 mm metal screws | 4.5 mm clearance | 8.0 mm diameter |

OptiTrack lists the 9.5 mm [MKR095M3](https://www.optitrack.com/accessories/95-mm-38-m3-markers)
and [MKR095M4](https://www.optitrack.com/accessories/95-mm-38-m4-markers). Official
product photographs show **female threaded sockets**. These versions therefore
use metal screws through the printed carrier, not printed male threads.
The bore/recess dimensions above are our design allowances, not manufacturer
specifications. Other sphere sizes have not been independently checked.

The shop does not publish socket depth or pitch on those pages. Use screws
that match the actual marker, check insertion depth and do not bottom them out.
The provisional 6 mm screws leave **2 mm projection** beyond each pad. The
raised fourth pad has a deeper rear head recess so all four marker screws can
use the same length. Each screw bears on 4 mm of printed material. An M3
socket head of 3 mm height is flush at the rear; a 4 mm-high M4 head projects
about 1 mm at the three short pads. Check your actual head dimensions.
Washers or a different length may be needed after measuring the real socket.

## Printing and assembly

Use the `print_ready/` folder for the chosen version. Print one saddle, one
outside jaw and one matching carrier, separately arranged at 100% in mm.
Optional small fit parts and the 2 mm blind-pilot coupon are included. One dot
on the coupon means the 6.3 mm depth; two dots mean 5.5 mm. The three main parts
are already oriented. Inspect first-layer contact and the saddle's outboard
boss overhangs in the slicer; add local support if needed, keeping bores clear.

Starting PLA settings are a 0.4 mm nozzle, 0.20 mm layers, four walls, five
solid top/bottom layers and 40% infill. These are starting settings, not a
strength rating. Check the actual pilot fit rather than assuming shrinkage.

1. Clean the holes and test screw grip **off the glasses**. Form the M2 threads
   gently by hand. Repeated removal can wear the direct PLA threads.
2. For M3/M4, put the four metal screws into the carrier from the rear and
   screw on the marker spheres from the outside. Verify screw projection
   and socket fit before tightening. No nuts or printed marker threads are used.
3. Attach the carrier to the orange pressure jaw with two M2 x 8 mm screws.
   For glue markers, remove the carrier from the glasses before applying glue
   and observe the adhesive's full cure instructions.
4. Add approximately 0.2-0.3 mm soft protective lining to the opposing contact
   faces. Seat the saddle around the straight left temple with its smooth
   wall facing the head, then fit the jaw/carrier on the outside.
5. Insert the remaining two M2 x 8 mm draw screws through the jaw into the
   saddle. The carrier's large round holes give driver access. Tighten
   gradually and evenly by hand only until sliding/twisting stops.
6. If it bottoms out while loose, adjust lining/fit. Do not increase torque
   until the temple bends or the PLA thread strips. Verify ear/head/hinge
   clearance and the actual worn camera view before capture.

The two rounded windows in the carrier are deliberate. The four smaller
positions on its face are two arm screws and two driver-access holes. Screw
versions add four marker attachment bores. Small accidental sliver/triangle
holes from the early rib layout have been removed.

## Profile, units and calibration

The mounting region spans original CAD Z=-58 to -22 mm. Original axes are
+X wearer left, +Y up, +Z forward. Measured temple height decreases from about
10.00 to 9.20 mm across the 36 mm region; width stays near 6.2 mm. Smooth lofts
follow the measured cross-section envelopes, leaving 0.4 mm axis clearance
for lining and print fit. The outer housing and pressure pad follow this taper.
The jaw's nominal stop gap is 1.20 mm; 0-1.0 mm travel is checked for interference.
The screw versions keep the same Y/Z marker layout, with taller pad faces for
rear screw heads. Their rendered 9.5 mm spheres are illustrative geometry, not
surveyed marker centres or an exact model of the manufacturer's socket/base.

Create and calibrate a separate rigid body in Motive for each marker set.
Three non-collinear reconstructed markers are the minimum; four provide an
extra when one is occluded. Check label swaps/dropouts throughout head motion.
Calibrate the marker-body-to-camera transform, and recheck after moving or
reinstalling the clamp. There is no keyed repeatable mounting datum. Factory
camera intrinsics and the reference CAD do not establish worn extrinsics.

## Verification evidence and limits

The builder checks valid single-solid B-reps, watertight single-component
STLs, jaw travel, aligned screw paths, closed pilot bottoms, marker screw
clearance from the printed parts/reference temple, and the expected count of
carrier openings. The approved glue STL exports match the current prototype
byte-for-byte. The M3/M4 clamp STLs are identical to the glue version.
The reference STEP hash is checked before rebuilding so another model cannot
silently reuse the measured profile.

The [baseline SMPL-X report](../assets/neon/marker_holder/validation/head_clearance_baseline.json)
checks neutral/male/female mean models and +/-5% neutral head-width sensitivity.
These are generic examples, not population percentiles or participant fits.
Glasses are placed from the existing eye-line/nasal-surface brow anchor, and
rigid temples are opened about nominal hinges based on the glasses alone.
The neutral example uses about 9 degrees extra left-temple opening from CAD.

The neutral baseline gives about 17 mm carrier-to-ear-neighbourhood clearance
and 3 mm inner-clamp-to-skin clearance. Across the five illustrative fits, the
inner-clamp minimum is about 1.9-4.2 mm. The
[M3/M4 neutral-head check](../assets/neon/marker_holder/validation/head_clearance_screw_variants.json)
includes the metal marker screws: the closest M3/M4 bolt-to-skin distances are
about 17.3/16.2 mm. No holder/marker/bolt skin intersections were found in these
examples. SMPL-X is not watertight, so signed distances are local normal-based
estimates; separate triangle-intersection checks were also performed.

![Generic head example](../assets/neon/marker_holder/validation/smplx_head_holder_example.png)

Physical grip, PLA thread durability, comfort, marker socket depth, actual
hinge opening and camera visibility remain untested. The visual fit changes
no head shape and is not an IMU registration or a camera calibration. It is
separate from recording playback; no captured poses/timestamps are changed.

## Rebuild

```bash
conda activate mocap_torch
python tests/build_neon_marker_holder.py --variant all
python tests/build_neon_marker_holder.py --variant m4 --output data/holder_trial
```

The shared environment already supplies OCP, NumPy and trimesh. Default
outputs go to ignored `data/neon_marker_holder/{glue,m3,m4}/`. The utility lives
in `src/common/neon/marker_holder.py`; asset-specific source hashes and shop
links are recorded beside the approved CAD. The original Neon geometry and
its camera/IMU relationships are unchanged.
