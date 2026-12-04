# Scene backgrounds

Keep each background's textures and related assets in its own theme folder:

```text
assets/background/
├── christmas/
└── test_scene/  # standalone metric table and floor
```

Add future backgrounds as sibling folders. Reusable scene helpers should
resolve this root through `utils.paths.BACKGROUND_ASSETS_DIR`.

The [table test scene](test_scene/README.md) includes a reusable 90 × 60 cm
table, 85 cm high, and a visualization entrypoint under `tests/`.
