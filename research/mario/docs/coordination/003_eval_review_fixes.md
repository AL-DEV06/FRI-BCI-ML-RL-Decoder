# Task 003: resolve Task 002 review findings before Colab execution

Scope: small corrections to phase2_eval_records.py, its focused tests, and
002_colab_eval_records_cell.md. Preserve existing work and frozen evidence.
Task 002's saved verification log records 16 passing tests; do not rerun the
campaign. No new source training, reserved-test access, commit or push.

## Required fixes

1. Colab cell: PINNED_COMMIT is currently applied only when REPO already exists.
   Apply checkout after either clone or fetch, and assert HEAD equals the
   requested revision when one is supplied. Keep the evaluator content digest
   pinned and refresh it after fixes. Exercise both paths with mocked commands.

2. The common-ID comparison currently computes the 1s score on the intersection
   but subtracts cls_mean from the unrestricted primary 2s cohort. This is only
   matched if every eligible 2s trial also has a valid 1s endpoint. Either prove
   and assert this invariant for every calibration/eval session, failing with an
   actionable message if violated, or score and fit BOTH sides on the explicit
   intersection and label the new 2s score separately from the frozen primary.
   Test a trial eligible at 3999ms but missing the exact 2999ms sample. Preserve
   the original primary result regardless. Compare identical scored sessions;
   do not silently drop different single-class sessions on the two sides.

3. Detailed manifest: record hashes of the actual development NPZ shards used
   and evaluator code (not only the Figshare catalog/config/checkpoints).
   Check shard subject/session metadata against the manifest before fitting,
   so mislabeled shard contents cannot bypass the reserved-subject guard.
   Add a test with a development filename containing reserved-subject metadata.

4. Handle missing diagnostic AUCs without formatting None as .4f in the report.
   If a diagnostic has single-class calibration, export an explicit unscorable
   status for its participant/session instead of omitting it while declaring
   the diagnostic executed. Test that reporting completes in that case.

## Delivery

Run relevant focused tests after edits. Save <=250 words at
outputs/agent_bridge/003_receipt.md with changed paths, checks and limitations.
Update the Colab execution guide's hash. Stop at a reviewable diff.
