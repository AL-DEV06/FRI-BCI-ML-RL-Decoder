# Dual-decoder EEG observation and replay wrapper

`DualBCIEnv` adds an isolated Gymnasium environment around the existing
RUKA-v2 model. `RukaPoseEnv`, existing pose-policy weights, and frozen EEG
outputs are preserved. Wrapper verification is separate from the
[CPU controller training and evaluation](mujoco_dual_bci_rl.md) benchmark.
No live EEG acquisition is performed.

## Evidence and provenance

The hand channel uses the frozen Ofner `reference9_car` motor-imagery module.
The wrist channel uses PerezBlanco2026's selected native-reference early MRCP
blend, recorded during overt motor execution with continuous visual feedback.
This is a **hybrid MI/ME empirical simulator**, not evidence that one person's
EEG can concurrently decode grasp and two wrist axes.

`configs/mujoco_dual_bci.json` pins the hand registry and wrist input SHA-256
values. Loading verifies the hand registry's manifest hash and every one of
its 22 entries, including the five prediction files. Wrist per-fold native
MRCP-blend files and their protocol, passed independent audit and operating
profile are pinned by the wrapper's separate config. Frozen outputs are read
only by the sampler; it never writes into either dataset's output directory.

Exact source schemas were inspected:

- Frozen hand rows contain `trial_id`, `subject`, `run`, `label`, `child`,
  `child_probability`, `movement_score`, and `output`. They lack task markers
  and string labels. Their numeric values are interpreted **only through the
  authenticated hand registry/manifest**, which names `hand_open_close` and
  the class order. The in-memory outcome has explicit strings. No source row
  is rewritten. An ordinary untagged integer-only file is rejected.
- Wrist rows already contain `task`, `label_name`, `child_name`, `output_name`
  and the same probability/ID fields. The required task is
  `wrist_four_direction_execution`. All string labels are checked against
  numeric codes; hand labels are never wrist aliases.

`EEGOutcome` is immutable and returns task, string emitted command, parent
score, saved child probabilities, participant ID, trial ID and saved child
choice. `REST` denotes the latent true intent; `HOLD` denotes an emitted
command. No raw integer intent is accepted by the sampler interface.

## Empirical sampler

`DualEEGTrialSampler` indexes each module by `(participant_id, true_intent)`.
Each draw selects **one complete saved test row with replacement**. Its gate
hold, emitted direction, parent probability and child probabilities remain
together. It never multiplies scalar hold rates by unconditional confusion
matrices. Both modules currently have saved child probabilities: two for the
hand and four for the wrist. If a whole module lacks them, its probability
block is omitted; partially missing rows are rejected.

The sampler accepts a `numpy.random.Generator` and is deterministic under its
seed. Options are:

| Config field | Default | Alternative |
|---|---|---|
| `sampling_mode` | `per_subject` | `pooled_empirical` |
| `participant_pairing` | `independent` | `same_numeric_id` |
| `concurrent_policy` | `independent_concurrent` | `max_margin_single_dof` |

In per-subject mode, reset chooses one person per module and all episode
draws use those people. Pooled mode samples uniformly across all evaluated
records for the requested true intent. Same-numeric-ID pairing is an artificial
domain-randomization choice: S01 in Ofner and S01 in PerezBlanco are different
people, with no established biological pairing.

By default both decoders emit on each tick. In the optional arbitration mode,
if both emit a non-HOLD, keep the larger `(parent_score - 0.65)` and suppress
the other command to HOLD; exact ties favor hand. Raw packets remain available
in `info`. Observations contain the effective command plus the original score
and probabilities, so suppression does not fabricate a different EEG posterior.

Sampling at 4 Hz is an emulator assumption. These are independent resamples of
offline trial-window decisions, not original overlapping 250 ms EEG decisions.
Within-row gate/child dependence is preserved; genuine temporal autocorrelation,
online decoder latency and joint cross-module brain signals are not measured.

## Physics and action mapping

The pinned compiled model has **21 joint-position actuators, no MuJoCo
tendons, and four existing DIP/PIP equality constraints**. The model uses
independent servos and disabled self-collision. It does not simulate the
hardware's tendon transmission or parallel-wrist linkage.

| Action indices | Existing actuators / role |
|---|---|
| 0–3 | index splay, MCP, PIP, DIP |
| 4–6 | middle MCP, PIP, DIP |
| 7–10 | ring splay, MCP, PIP, DIP |
| 11–14 | pinky splay, MCP, PIP, DIP |
| 15–17 | thumb CMC, MCP, IP |
| 18 | `base_pitch_servo` → `base_pitch` |
| 19 | `wrist_yaw_servo` → `wrist_yaw` |
| No policy action | Separate `base_yaw_servo` stays at zero |

The two selected wrist joints move the palm about approximately perpendicular
axes at neutral. The separate `base_yaw` belongs to another model branch and
is not substituted for the palm's yaw joint. Mapping signs are simulation
conventions: flexion = +0.3 rad pitch, extension = −0.3, radial = +0.3 yaw,
ulnar = −0.3; other wrist axis remains at zero. These signs are not a
hardware-calibrated anatomical mapping. Complete actuator IDs, joint names and
actual control ranges are recorded in the verification JSON.

The 20-dimensional action Box is `[-1,1]`. Each component maps affinely to
its actuator's actual `ctrlrange`, with a 2 rad/s target slew limit by default.
Targets ramp and are clamped during **every physics substep**. Actions are
not hard-masked by emitted HOLD: the policy must learn to interpret ambiguous
or intermittent evidence rather than having latent intent applied by the
environment. The existing hand-only environment's HOLD semantics are unchanged.

One BCI step lasts **0.25 s = 125 × 0.002 s**. Non-integer timestep ratios
are rejected. `mj_step` advances at each substep. No old 20 ms control interval
is reused or rounded to 12/13 steps.

## Observation contract: 80 finite values

The flat `float32` Box is bounded by `[-1,1]` throughout:

| Slice | Size | Contents |
|---|---:|---|
| 0:21 | 21 | Joint positions normalized with model control ranges |
| 21:42 | 21 | Joint velocities divided by 20 rad/s |
| 42:62 | 20 | Previous normalized policy action |
| 62:65 | 3 | Effective hand command one-hot: HOLD, OPEN, CLOSE |
| 65:67 | 2 | Hand parent probability, probability minus 0.65 |
| 67:69 | 2 | Saved hand OPEN/CLOSE probabilities |
| 69:74 | 5 | Effective wrist command one-hot: HOLD, FLEXION, EXTENSION, RADIAL, ULNAR |
| 74:76 | 2 | Wrist parent probability, probability minus 0.65 |
| 76:80 | 4 | Saved wrist direction probabilities |

Proprioception is clipped at those normalization bounds; clipping is reported
in `info`, and full physical state is retained in MuJoCo. Gate score/margin
and probability values are the recorded floating-point outputs. The actor
receives no participant ID, trial ID, phase clock, latent intent, target angle,
servo goal, camera image, object pose or other scene context. Rendering is
available separately and does not enter observation.

At reset the environment returns the first EEG packet. A step applies the
policy action over the current BCI interval, computes reward for that interval's
latent target, and returns the next interval's EEG packet. At phase boundaries,
`info.action_interval_intent` identifies the just-completed interval while
`info.latent_intent` identifies the returned observation's phase. This prevents
off-by-one target/reward attribution. Terminal observations retain the last
packet; reset is required after truncation.

## Latent schedule and baseline reward

Default episodes last 96 ticks (24 seconds). Independently selected hand and
wrist intents persist for 8–16 ticks (2–4 seconds). A supplied reset schedule
can define explicit intent phases; it must cover the episode and use valid
task strings. Schedule labels and setpoints are hidden from observations.

Rewards contain negative normalized mean-squared finger posture error and
negative normalized mean-squared wrist error, plus `−0.01 * sum((action -
previous_action)^2)`. Error weights default to one. OPEN/CLOSE use the existing
finger goals. Latent REST tracks the midpoint between OPEN/CLOSE for the hand
and zero pitch/yaw for the wrist: **neutral hold**, explicitly distinct from an
emitted HOLD gate. Reward terms and true intents appear only in `info` and
the reward calculation. No object/grasp-contact success is inferred from pose
tracking reward.

## Use and verification

Use `.venv-mujoco` from the repository root. All required physics, Gymnasium
and SB3 dependencies are already in `requirements-mujoco.txt`; EEG model
libraries are not needed to sample the frozen JSON predictions.

```python
from mujoco_hand.dual_bci_env import DualBCIEnv

env = DualBCIEnv()
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.dual_bci_verify --output outputs/mujoco_dual_bci_20261202_verified
.\.venv\Scripts\python.exe -m scripts.verify_wrist_read_only
.\.venv\Scripts\python.exe -m pytest -q
.\.venv-mujoco\Scripts\python.exe -m unittest discover -s mujoco_hand/tests -v
```

Choose a fresh verification output directory on repetition. The verifier draws
**25,000 ticks per true intent, 200,000 total**, checking full emitted/child
joint tables, emitted-command frequencies and conditional forwarded accuracy
against saved records within 1.5 percentage points. It also runs Gymnasium's
checker, five random multi-episode rollouts, a counterfactual oracle test, and
two CPU PPO rollouts of 16 steps each if SB3 is installed. No checkpoint is
saved and no full policy training is performed.

`scripts.verify_wrist_read_only` calls the existing independent wrist audit
but intercepts its final JSON write: it requires the result to match the frozen
audit and performs no write. The required initial run of the legacy audit CLI
rewrote its audit JSON with identical content; all hashes remained unchanged.
The read-only runner avoids that legacy side effect in future verification.

The final report, full source/sampled joint tables, artifact paths/hashes,
observation slices, actuator mapping and smoke status are under
`outputs/mujoco_dual_bci_20261202_verified/`. The earlier verification output
is preliminary and predates the explicit floating-point endpoint clamp.
The project test suites passed **79 tests + 8 subtests** (one optional group
skipped, two existing pyRiemann warnings) and **24 MuJoCo tests**, including
the original 13. Frozen hand and wrist hashes were checked again after testing.

[Gymnasium environment contract](https://gymnasium.farama.org/api/env/)
and [MuJoCo Python stepping API](https://mujoco.readthedocs.io/en/stable/python.html)
describe the underlying APIs used by this separate environment.
