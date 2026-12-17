# desk_cups_carrots_1210

This asset reconstructs the known 90 x 60 cm white tabletop and six equal grey
cups at the user-specified A--F points. Coordinates are metres, with the table
centre at X=Y=0, X to table-right, Y toward the far row and Z up.

Estimated common cup dimensions are 10.0 cm high, 9.0 cm top outer diameter and
6.0 cm bottom outer diameter. Conservative image-derived ranges are 9.0--11.5,
8.2--9.8 and 5.2--6.8 cm respectively. These are monocular estimates from
aligned Neon frame 349, not independently surveyed measurements.


The D/E/F carrot instances reuse `../carrot/CARROT_1210_ESTIMATED_19CM.npz`
without scale changes. Their image-axis estimates initialize a MuJoCo contact
solve against hollow cup collision volumes. The baked, collision-settled
tilt/azimuth pairs are D=27.65°/234.91°, E=27.24°/155.76° and
F=14.10°/67.77°. Thus D points toward -X/-Y, E toward -X/+Y, and F has a
smaller +X/+Y tilt. These remain image-derived poses rather than measured 6-DoF
ground truth.

Each cup uses 32 convex tapered wall panels plus a solid bottom for collision;
each carrot uses separate convex root and leaf hulls. The visible cup and carrot
meshes remain separate from the transparent collision geoms.

`visualize_desk_scene.py` performs a 2.5 s contact settle before opening the
window. Add `--simulate` to continue stepping the collision dynamics while the
viewer remains open.

The tabletop height (75 cm), 3 cm slab thickness and four legs are visualization
assumptions because only tabletop length and width were supplied. They do not
affect cup coordinates relative to the tabletop.

The tabletop slab, four legs and all cup wall/bottom panels are collision-enabled.
Object collision geoms use `contype=1, conaffinity=3`, allowing object-object and
SMPL-X-object contact while the SMPL-X proxy can suppress self-collision.

## Files and visualization

- `desk_cups_carrots_1210.xml`: directly loadable MuJoCo scene.
- `desk_cups_carrots_1210.glb`: coloured scene in metres.
- `DESK_CUPS_CARROTS_1210.npz`: pickle-free merged mesh archive.
- `desk_cups_carrots_1210_preview.png`: metric perspective and top views.
- `desk_cups_carrots_1210_report.json`: dimensions, poses, evidence and limitations.

From the repository root:

```bash
conda run --no-capture-output -n mocap_torch \
  python tests/visualize_desk_scene.py assets/avatar/desk_cups_carrots/desk_cups_carrots_1210.xml
```
