# Neon marker holder prototypes

The current `chi_testing` assembly is documented in
[Neon with markers](../README_neon_with_markers.md) and loaded through
`../neon_with_markers.xml`: 10 mm balls, 8.5 mm base-to-center offsets and an
8 mm hinge-axis-to-red-clamp-front gap. The prototypes below are preserved
reference CAD; their preview marker sizes, screws and placement do not override
that current assembly.

Three versions of the detachable left-temple holder are preserved here:

| Version | Marker connection | Main carrier STL |
| --- | --- | --- |
| [Glue baseline](glue/) | 10 mm flat marker bases glued into 10.4 mm seats | `glue/print_ready/neon_pla_marker_arm.stl` |
| [M3](m3/) | Rear-loaded M3 metal screws into female marker sockets | `m3/print_ready/neon_m3_marker_arm.stl` |
| [M4](m4/) | Rear-loaded M4 metal screws into female marker sockets | `m4/print_ready/neon_m4_marker_arm.stl` |

Each version includes its assembly STEP, print-ready STLs, fit samples and
geometry-check results. Print at **100% scale in millimetres**. STEP files keep
CAD assembly coordinates; the individual STL files are centred and oriented
for slicing. The saddle and pressure-jaw STLs are identical across versions;
only the marker carrier changes. Keep the four M2 x 8 mm clamp/arm screws.

Read the [assembly, hardware and validation guide](../../../docs/neon-marker-holder.md)
before printing. The screw versions are designed around OptiTrack's 9.5 mm
MKR095M3/MKR095M4 examples. Product socket depth is not published: check the
actual marker and adjust screw length/washers before tightening. Physical
fit, thread grip in PLA and worn comfort are untested.

![M3 and M4 versions](m3_m4_finished_versions.png)

## Rebuild

From the repository root in `mocap_torch`:

```bash
python tests/build_neon_marker_holder.py --variant all
# Or build one version to a fresh folder:
python tests/build_neon_marker_holder.py --variant m3 --output data/holder_trial
```

Defaults write to ignored `data/neon_marker_holder/`; they do not overwrite
these approved assets. The CAD module uses `common.paths`, the reference STEP
and `temple_profile.json`. Its source-hash guard rejects another reference CAD.
The common generator is `src/common/neon/marker_holder.py`.

## Provenance and limits

The original Neon geometry is unchanged. Source revision and upstream terms
remain in the [parent asset folder](../README.md). [provenance.json](provenance.json)
records the source STEP hash and official marker links. Clearance calculations
are geometric checks, not a physical strength or comfort certification.

[SMPL-X clearance examples](validation/) use generic means and an approximate
nose/brow fit with extra temple opening. No new licensed model files, head mesh,
recordings or participant-specific geometry are included here. The reported
skin clearances are not a measured fit for the operator. Switching marker
versions changes optical marker centres and requires recalibration in Motive.
