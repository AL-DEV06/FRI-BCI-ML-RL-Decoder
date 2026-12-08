# Angel's calibrated decoder and CPU control benchmark

The shared root packages contain the causal hand/wrist decoder and RUKA MuJoCo implementation. This folder provides a small evidence snapshot for review without downloading EEG or training policies.

| Evidence | Contents |
|---|---|
| [Hand metrics](evidence/hand/metrics.json) | Frozen confusion matrices, gate errors, child/system BA and per-fold scores |
| [Hand verification](evidence/hand/verification.json) | Recorded freeze checks |
| [CPU control metrics](evidence/cpu_control/metrics.json) | All eight controller/mode comparisons and profile/intent breakdowns |
| [CPU verification](evidence/cpu_control/verification.json) | Recorded integrity, tests and independent metric recomputation |
| [CPU config](evidence/cpu_control/config_snapshot.json) | Pilot settings |
| [Training summary](evidence/cpu_control/training_summary.json) | Best/final checkpoint validation |
| [Copy manifest](evidence_manifest.json) | Original local paths and SHA-256 checksums of every copied evidence file |

![Training and validation curves from the completed CPU pilot](evidence/cpu_control/training_curves.png)

Files are byte-identical copies of selected completed experiment outputs, promoted on December 7, 2026. The manifest authenticates the copies; it does not replace full provenance, raw tick logs, or frozen prediction/model artifacts. Reported verification describes the original pilot, not a newly executed training campaign. Original output directories remain local and unchanged.

Read the [results interpretation](../../docs/RESULTS.md), [reproduction requirements](../../docs/REPRODUCIBILITY.md), and [final report](../../reports/final_report/README.md). Mario's independent work remains under [research/mario](../mario/README.md).
