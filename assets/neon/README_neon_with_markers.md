# Neon with markers

Use `neon_with_markers.xml` for the standalone mounted glasses and `scene_with_markers.xml` to inspect the assembly. The mounted version reuses the original Neon meshes and camera-to-IMU transforms from `neon.xml` and `scene.xml`.

- The mount carries three 10 mm marker balls with CAD IDs 1, 2, and 4. Each ball centre sits 8.5 mm out from its circular base along the base normal, leaving 3.5 mm of clearance below the ball.
- Marker 3 and its tracking site were removed for the test. Its arm, bolt, and nut are still fitted. The base on that arm extends 12 mm farther out than the other bases. `marker_mount.json` records all four source CAD mount locations and uses `marker_present` to identify the installed balls.
- The black carrier and red clamp come from the original three-part `neon_holder_m4` Onshape assembly.
- The front of the red clamp sits 8 mm behind the temple hinge axis, measured along the temple. The hinge axis is defined by four coaxial cylindrical bearing surfaces of radius 0.65 mm on the mounting side of the front frame. Use this datum for placement. The earlier measurement was 10 mm from the rear face of the front frame to the clamp. See `marker_mount.json` for the measurement details.
- The simplified M4 × 12 bolt and M4 hex nut are visual references. Their models omit threads and drive details. The threaded depth inside the marker ball has not been measured. Use the hardware models for inspection of the assembly.
- The sites `neon_marker_1_center`, `neon_marker_2_center`, and `neon_marker_4_center` mark the three ball centres for tracking and calibration. CAD IDs follow the source model's Z order from front to back. Use a separate correspondence to map these IDs to the motion-capture labels.
- The added parts are visual geometry only, without mass, inertia, or collisions.

Run the inspection viewer from the repository root.

```bash
python -m mujoco.viewer --mjcf assets/neon/scene_with_markers.xml
```

`marker_mount.json` records the final ball centre coordinates and mounting reference in metres. `neon_with_markers_preview.png` shows the current three-marker assembly. `marker_mount_validation.json` preserves the earlier four-marker geometry checks. Use the XML for the current configuration.
