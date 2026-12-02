# Research direction after the Phase 2 pilot

## Established position
Two recorded-EEG robot studies are packaged. The robot manipulation policy is
externally pretrained; project contributions include EEG decoding, request
logic and the replay harness. The Stieger pilot reports 13-source-person mean
development AUC 0.7142 versus scratch 0.6883, improving 7/8 participants.
These are development findings conditional on eligible cued trial endpoints.
They do not establish reliable asynchronous intent or better robot control.

## Execution order and decision points
1. Run Task 002/003 detailed evaluation on the existing six source checkpoints.
   User runs the prepared Colab cell. Preserve per-trial/seed/session evidence,
   common-ID sensitivity, cue diagnostics and input hashes in a new directory.
   Review primary parity against the pilot; investigate discrepancies before
   interpreting a gain. A strong cue diagnostic identifies a confound to study,
   not proof that primary decoding is entirely cue driven.
2. If no data-integrity or calibration-isolation defect is found, complete the
   already-declared 44-source-person comparison: same architecture, fixed update
   budget, three seeds and personal calibration. The pilot met its allocation
   rule. Do not invent a new cutoff after viewing diagnostics. Document any
   protocol amendment separately. Compare 4/13/44 source scales on development
   people and report participant variability and fixed-budget limitations.
3. Freeze the final method, preprocessing, calibration budget, metrics and
   failure handling before opening the ten reserved test participants. Verify
   their isolation from actual artifacts. Evaluate once; report every person
   and participant-level uncertainty. Preserve the development/test distinction.
4. Close the scaling study with its own result, positive or negative. Update
   the report and reproduction guide with exact revisions and recovery hashes.

## The substantive next research question
Can EEG history produce earlier intentional requests at the same unwanted-start
rate, across days and participants? This needs an event/stream objective and
evaluation, not merely more source training on four-second trial endpoints.

Before implementation, audit continuous data and labels: distinguish deliberate
relaxation, intertrial idle, cue transitions and unavailable labels. Do not turn
all unlabeled time into REST. Include early-ended trials rather than silently
restricting to late survivors. Preserve real transitions and causal filtering.
Berlin already inspected here is an exploratory development resource; use a
separately frozen, untouched evaluation source for confirmatory claims.

Compare a frozen EEG decoder plus the existing accumulator against one bounded
causal sequence/request model. Give both the same history and calibration data.
Use clock-only, no-EEG and shuffled-EEG controls to test timing shortcuts. Freeze
false-start operating points using development/calibration data only; measure
false starts per idle minute, episode detection, delay, post-stop requests and
short-event performance. Count participants as the independent cohort units.
Choose any new architecture only after this measurement contract is written.

Only a measured command-level improvement justifies another matched robot replay.
Keep robot policy, starts, time budget and physical retention criteria fixed so
the replay tests the request improvement. Robot-policy adaptation to interruptions
is a separate future question requiring its own demonstrations/training and
unseen-start evaluation. Neither project currently establishes live human control.

## Agent work contract
One bounded task and one compact receipt at a time. Antigravity implements;
Codex reviews the diff and evidence; the user runs prepared Colab cells.
Store logs and artifacts as files instead of duplicating chat histories.
No broad architecture sweep or multi-GPU campaign until a specific experiment
needs that compute. Synthetic tests validate code, not scientific performance.
