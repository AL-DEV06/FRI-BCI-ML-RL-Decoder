# CPU dual-decoder control experiments

This module trains controllers for the verified 80-observation, 20-control
`DualBCIEnv`. It reads frozen Ofner hand and PerezBlanco wrist trial predictions;
it does not retrain, recalibrate or modify either EEG decoder. Use the existing
`.venv-mujoco` from the repository root. No dependency installation is needed.

## Verified pilot: 2026-12-02

Both PPO variants completed **300,000 timesteps**, training seed 0, with four
CPU workers and ten stacked observations. Best checkpoints were chosen by
validation before the same 100 test episodes per controller. Final checkpoints
were evaluated separately. Higher raw episode return is better.

| Controller, independent concurrency | Return mean +/- SD | Hand MAE (rad) | Wrist MAE (rad) |
|---|---:|---:|---:|
| Neutral hold | -4.998 +/- 0.914 | 0.2425 | 0.1215 |
| Classical EMA + PD | **-4.711 +/- 0.982** | 0.2436 | 0.1268 |
| Native PPO, best | -13.324 +/- 1.823 | 0.4209 | 0.1850 |
| Native PPO, final | -13.644 +/- 1.822 | 0.4201 | 0.1899 |
| Synergy PPO, best | -10.447 +/- 1.351 | 0.2939 | 0.2203 |
| Synergy PPO, final | -10.482 +/- 1.610 | 0.2881 | 0.2232 |

The synergy policy improved on native PPO but neither PPO variant beat either
baseline on mean return or overall hand/wrist MAE. **Do not promote these PPO
checkpoints over the classical reference.** EMA had the best return; neutral
hold had the lowest raw MAE. Reward uses joint-range-normalized squared errors
and an action-change penalty, which explains why its ranking can differ from MAE.

Max-margin arbitration slightly lowered mean return: EMA -4.752 versus -4.711
independent, and validation-selected synergy -10.495 versus -10.447 independent.
It provided no mean-return improvement in this pilot. The paired changes were
-0.0408 +/- 0.0133 SE and -0.0478 +/- 0.0889 SE respectively, conditional on
these fixed empirical participant profiles.

Timed learning plus validation took 2,932.5 s for native PPO (102.3 steps/s)
and 946.3 s for synergy PPO (317.0 steps/s); setup and final saving are outside
that stopwatch. One training seed is exploratory evidence. RecurrentPPO was
skipped because `sb3-contrib` was absent. All frozen EEG artifacts and installed
package versions were preserved.

The complete local report, full/last-half per-intent errors, profile breakdowns,
reward components, 800 evaluation episode logs, 76,800 tick records, matched
checkpoints/statistics, curves and verification are under
`outputs/mujoco_dual_bci_rl_20261202/`. Outputs remain ignored by Git.

## Controllers

| Controller | Memory and action interface |
|---|---|
| Neutral hold | Exact static neutral posture; 20 normalized controls |
| Classical EMA + PD | Three causal belief accumulators, proportional/velocity feedback and target rate limiting; 20 controls |
| Native PPO | Ten stacked observations (800 values); 20 controls |
| Synergy PPO | Same ten stacked observations; aperture, wrist pitch and wrist yaw mapped to 20 controls |
| Recurrent PPO | Conditional: runs only when `sb3-contrib` already exists; otherwise skipped without changing packages |

The actors receive only the documented observation. The classical controller's
calibration contains static joint ranges, canonical OPEN/CLOSE/neutral poses,
joint order, velocity scaling and timestep. It never reads an environment,
`info`, the current goal, latent intent, or MuJoCo state. Proprioception is
decoded from the observation. A separate scoring wrapper reads physical state
and pre-step goals **for metrics only**. These labels are not policy inputs.

The classical defaults are fixed before evaluation: active EMA time constant
0.75 s, HOLD decay 2 s, proportional correction 0.25, velocity damping 0.02,
and target slew 2 rad/s. Accepted evidence is the signed difference between
child probabilities, gated by emitted non-HOLD and parent score >= 0.65.
HOLD decays belief toward neutral. These are transparent defaults, not tuned
on the test seeds. Raw child probabilities are model scores, not certified
posterior probabilities of biological intent.

Synergy aperture -1 = CLOSE, 0 = neutral midpoint, +1 = OPEN. Wrist actions
map linearly to +/-0.3 rad and are clipped to physical control ranges. The
underlying environment still records the previous **native 20-control**
action and computes the smoothness penalty in that same space. This makes
smoothness comparisons between action spaces meaningful.

The synergy space restricts fingers to the canonical OPEN–CLOSE segment and
wrist targets to +/-0.3 rad. Native PPO explores the full physical servo ranges.
Any gain therefore reflects both dimension reduction and a stronger pose/range
prior; it cannot be attributed to dimension reduction alone.

## Training protocol

`configs/mujoco_dual_bci_rl.json` defines the pilot. Each RL variant gets
300,000 **aggregate environment timesteps**, seed 0, and identical PPO
settings. This is one training seed; algorithm-wide conclusions need repeats.
An initial 128-step-per-worker rollout benchmark chooses between one dummy
worker and four subprocess workers. The total rollout remains 1,000 samples
(250 steps x four workers or 1,000 steps x one worker), batch size 250,
10 epochs, learning rate 0.0003, gamma 0.98, GAE lambda 0.95, clip 0.2,
entropy coefficient 0, and two 128-unit hidden layers. Torch uses one thread.
Both variants use the selected worker setup. CPU versions, benchmark FPS,
training wall time, and exact step counts are saved.

Wrappers, from inside to outside:

1. `DualBCIEnv`, optional synergy action wrapper, `Monitor`.
2. `SubprocVecEnv` (spawn on Windows) or `DummyVecEnv`.
3. `VecFrameStack(n_stack=10)`, with per-episode reset padding.
4. `VecNormalize(norm_obs=True, norm_reward=True, clip_obs=10, gamma=0.98)`.

The history spans ten 0.25 s BCI intervals (2.5 s). Normalization learns only
from training observations/rewards. Validation copies the training statistics
at every callback, freezes them, and uses **raw rewards**.

An `EvalCallback` runs every 25,000 aggregate steps on the same 10 validation
episodes, two per profile. It restarts the fixed suite each time. The best
raw validation return saves `best_model.zip` and **matching**
`best_vec_normalize.pkl` at the same event. `final_model.zip` uses the final
`vec_normalize.pkl`. These pairs must not be mixed. Since SB3 calls evaluation
before the final gradient update, the saved final model also receives a separate
fixed-suite validation pass; that result is recorded in
`training_summary_with_final_validation.json`. Checkpoint/top-variant selection
uses the callback's best score, not held-out evaluation scores.
Reloading each best checkpoint with its own statistics must also reproduce the
original fixed-suite validation score within 0.00002 raw return. Both best and
final validation episode/tick logs are saved under `checkpoint_validation/`.

## Running and outputs

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.train_dual_bci_rl
```

The default output is `outputs/mujoco_dual_bci_rl_20261202/`. The runner refuses
a nonempty output directory. To repeat, copy the small RL configuration,
choose a new output directory, and pass `--config configs/your_new_config.json`.
`--steps` permits explicitly labeled smoke runs; do not report those as the
300,000-step experiment. No training resume/overwrite is implicit.

To train first and evaluate separately:

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.train_dual_bci_rl --train-only
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.eval_dual_bci --output outputs/mujoco_dual_bci_rl_20261202
```

The evaluation command also refuses existing evaluation outputs. It saves:

- Best/final policy checkpoints and separately matched normalization files.
- Monitor CSV, PPO progress CSV/JSON, and validation curves (`evaluations.npz`).
- Configuration snapshots, package versions, source hashes and checkpoint hashes.
- Fixed evaluation suite, compressed per-tick logs and per-episode JSON.
- `metrics.json`, `report.md`, training summary, and verification evidence.

All generated outputs, downloaded data and virtual environments remain ignored
by Git. Code and documentation can be reviewed independently of large outputs.

## Evaluation and interpretation

The held-out **simulation seed** suite has 100 episodes: seeds 20100–20119
through 20500–20519, 20 per numeric profile S01–S05. Validation uses
10100–10101 through 10500–10501. Training initializes workers at seed 0 and
the next worker seeds; subsequent resets continue each worker's RNG stream.
Evaluation forces the same numeric participant ID for both modules, without
claiming that those are the same humans. Training samples the two IDs
independently. These are known empirical participant profiles, not newly
held-out people or EEG records.

All controllers get identical raw EEG packet/intent traces. A hash per episode
checks pairing even when policy actions or arbitration differ. Both best and
final RL models are evaluated deterministically with frozen observation
normalization and raw rewards. The classical controller and the best
validation-selected RL checkpoint additionally receive the same test suite
under max-margin arbitration. This is an inference-time arbitration ablation,
not retraining. It suppresses the losing emitted command when both modules
fire; original scores/probabilities remain in the observation. It does not
enforce a physical single-DOF action constraint.

Metrics include raw episode return mean/population SD; hand, pitch, yaw and
smoothness reward components; joint-space MAE/RMSE for full phases and their
last halves; per-intent and per-profile errors; native-action L2 changes and
conditional control-reversal rate. Error scoring uses the intent and target
for the interval just completed, including at phase boundaries. Hand and wrist
REST are separate groups. Wrist intent errors average the two axes. Reward
component sums are checked independently against each raw episode return.

Required limitations:

- The emulator combines Ofner **motor imagery** and PerezBlanco **motor
  execution** from different cohorts. No simultaneous dual EEG was measured.
- IID draws preserve gate/score/child dependence inside each saved trial, but
  omit authentic continuous EEG autocorrelation and decoding latency. Ten
  independent draws can be more informative than ten correlated live windows.
- The RUKA model uses joint-position servos, existing equality constraints and
  disabled self-collision. It does not simulate tendon routing or parallel-wrist
  transmission mechanics. Pose tracking is not object-grasp success.

## Verification

```powershell
.\.venv-mujoco\Scripts\python.exe -m unittest discover -s mujoco_hand/tests -v
$env:_MNE_FAKE_HOME_DIR = Join-Path $PWD 'outputs/eeg_hand_monitor/mne_config'
.\.venv\Scripts\python.exe -m scripts.freeze_hand_grasp --verify
.\.venv\Scripts\python.exe -m scripts.verify_wrist_read_only
.\.venv\Scripts\python.exe -m pytest -q
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.verify_dual_bci_rl
```

The new tests cover physical synergy mapping/bounds, observation-only causal
EMA behavior, forced-profile reproducibility, stack/normalization reloads,
matched best-checkpoint statistics, evaluation reproducibility and interval
scoring at phase boundaries. Read-only sampler construction authenticates
all frozen input hashes; the older mutating wrist audit CLI is not used.
The final verifier checks package versions, checkpoint hashes, frozen-file byte
hashes, test/audit logs, and independently recomputes metrics from saved tick
logs. Training automatically captures the frozen-file snapshot and exact source
copies at startup. The `verify_dual_bci_rl --before` option can capture an
initial snapshot for an older run that predates this automatic bookkeeping;
it refuses to replace an existing snapshot.
