# Reviewed Wen 1210 hand layout

Recovered byte-for-byte from the supplied successful
`data/1210/reconstruction/neon_3_hands_v18/body/marker_layout.json`.
SHA-256: `7c9fba525be971302451280e8fdd6ade51719b4b47e031601354fc3cfdc4c33d`,
matching `finger_mapping.sha256` in its fitting report.

The JSON preserves the user-confirmed marker identities, original raw labels,
nominal SMPL-X vertex seeds and 10 mm marker-centre standoff. Surface attachments
remain estimates. The `identity_review` path inside the JSON is historical
provenance; that separate review file was not in the supplied export and is not a
runtime input. The reviewed assignments are fully recorded in `marker_sources`
and `layout_metadata.semantic_label_map`. No identities were inferred to recreate
this file.

The file is now tracked explicitly so a fresh clone retains the required mapping.
