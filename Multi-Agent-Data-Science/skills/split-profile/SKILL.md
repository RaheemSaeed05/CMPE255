---
name: split-profile
description: Prepare an auditable binary classification cohort, separate related examples and release a development-only profile before model selection.
---

Define one prediction per observation, the positive class, available-at-prediction-time features and the intended population. Verify the source checksum and record all exclusions. Stop on an unrecognized schema, label or source version.

1. Retain only the documented allowlist. Apply schema-level parsing and missing-value tokens. Leave imputation, scaling, encoding and learned feature selection to the fold-local modeling pipeline.
2. Identify source duplicates, repeat entities and shared predictor vectors. Keep related records together with stable group identifiers. Preserve distinct people with matching inputs as a group. Document unobservable relationships.
3. Freeze the first fold from a seeded stratified group split as the holdout. Check for overlapping groups or source row identifiers. Do not retry seeds for a preferred class balance or score.
4. Profile class balance, missing values, numeric quartiles and common categories on development rows only. Hand the modeler development features, labels and aligned group identifiers. The coordinator keeps the reserved rows for final evaluation.
5. Emit the source, checksum, split rule, exclusions, counts and development summaries. Halt if a required integrity check fails.

For the two bundled benchmarks, call `data_stage.prepare(name)`. The coordinator routes its returned partitions separately. See `data/README.md` for feature availability, provenance and scope.
