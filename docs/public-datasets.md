# Public Dataset Coverage

## Primary benchmark sources

| Dataset | View | Action coverage | Error coverage | Role |
|---|---|---|---|---|
| IKEA ASM | Fixed front, side, and top RGB | 33 labels, 31 meaningful action-object labels | None | Action recognition and temporal segmentation |
| Assembly101 | Eight fixed RGB views plus egocentric views | 202 coarse and 1,380 fine classes | Wrong order, wrong position, unnecessary action, correction | Explicit mistake benchmark |

Supplemental sources are HA-ViD for structured action/object/target/tool
relations, MECCANO for assembly action diversity, and IndustReal for omissions,
wrong parts, and incorrect completion states. Egocentric-only sources are not
reported as fixed-camera performance.

Official links and license notes are machine-readable through:

```bash
python3 -m sop_benchmark catalog
```

## Normalized action ontology

`idle_other`, `inspect`, `pick_grasp`, `place_put`, `move_approach`, `hold`,
`align_position`, `insert_plug_fit`, `attach_assemble`, `detach_remove_pull`,
`tighten_screw`, `loosen_unscrew`, `rotate_flip`, and `slide_push`.

Every action may retain a manipulated object, target, and tool. The source ID
and label are always preserved.

## Normalized error ontology

`omitted_step`, `wrong_order`, `wrong_object_or_tool`,
`wrong_position_or_orientation`, `incomplete_step`,
`unnecessary_or_repeated`, and `correction`.

`correction` is a recovery state rather than an error severity. Metrics report
an error type as `not_measured` when the chosen public split lacks ground-truth
coverage.

## Assembly101 public annotation audit

The official mistake repository was audited on 2026-08-11:

- 328 sequence CSV files
- 3,964 temporal segments
- 2,927 correct segments
- 707 mistake segments
- 330 correction segments
- verbs: 3,253 `attach`, 704 `detach`, 6 `position`, and one malformed
  `interior` verb on a correction row
- mistake remarks: 162 wrong order, 108 wrong position, 376 unnecessary
  detach operations, plus spelling variants and context-caused mistakes

All 3,964 rows pass the adapter after explicit source-preserving normalization.
The adapter records the malformed correction verb and expands one zero-duration
correction to one frame with an `interval_repair` provenance field.

