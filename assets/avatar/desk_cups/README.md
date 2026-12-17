# desk_cups_1210

This asset reconstructs the known 90 x 60 cm white tabletop and six equal grey
cups at the user-specified A--F points. Coordinates are metres, with the table
centre at X=Y=0, X to table-right, Y toward the far row and Z up.

Estimated common cup dimensions are 10.0 cm high, 9.0 cm top outer diameter and
6.0 cm bottom outer diameter. Conservative image-derived ranges are 9.0--11.5,
8.2--9.8 and 5.2--6.8 cm respectively. These are monocular estimates from
aligned Neon frame 349, not independently surveyed measurements.

The tabletop height (75 cm), 3 cm slab thickness and four legs are visualization
assumptions because only tabletop length and width were supplied. They do not
affect cup coordinates relative to the tabletop.

The tabletop slab, four legs and all cup wall/bottom panels are collision-enabled.
Object collision geoms use `contype=1, conaffinity=3`, allowing object-object and
SMPL-X-object contact while the SMPL-X proxy can suppress self-collision.

## Files and visualization

- `desk_cups_1210.xml`: directly loadable MuJoCo scene.
- `desk_cups_1210.glb`: coloured scene in metres.
- `DESK_CUPS_1210.npz`: pickle-free merged mesh archive.
- `desk_cups_1210_preview.png`: metric perspective and top views.
- `desk_cups_1210_report.json`: dimensions, poses, evidence and limitations.

From the repository root:

```bash
conda run --no-capture-output -n mocap_torch \
  python tests/visualize_desk_scene.py assets/avatar/desk_cups/desk_cups_1210.xml
```
