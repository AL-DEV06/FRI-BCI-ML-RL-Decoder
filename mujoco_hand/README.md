# RUKA-v2 hand in MuJoCo

This is the primary hand simulation path for the BCI project. It imports
the official RUKA-v2 URDF and meshes at revision
`f19818821c90f985be30ce3ea7b35e5c5db6b7ce`, compiles 21 joint-position
actuators, and trains an 18-action finger controller. The three wrist/base
joint targets stay neutral. OPEN and CLOSE use configured finger poses,
and HOLD preserves the last servo targets.
[Official RUKA-v2 repository](https://github.com/ruka-hand-v2/RUKA-v2)

The initial task measures OPEN/CLOSE/HOLD pose tracking with an anchored
base and self-collision disabled. The independent servos simplify the
hardware's tendon transmission. A successful episode reaches mean
normalized joint error at most 0.06 for the last 0.5 seconds of a
four-second episode. Joint error is averaged over the 21 actuators.
These results describe pose tracking. Object contacts, grasp acquisition,
tendon coupling and hardware validation require further implementation.

## Install on Windows

Run from the project root. The tested local runtime is Python 3.14 with
MuJoCo 4.1.0, Gymnasium 1.2.3, Stable-Baselines3 2.9.2 and CPU PyTorch
2.15.0. The environment has its own interpreter.

```powershell
python -m venv .venv-mujoco
.\.venv-mujoco\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv-mujoco\Scripts\python.exe -m pip install -r requirements-mujoco.txt
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.assets --download --build
.\.venv-mujoco\Scripts\python.exe -m unittest discover -s mujoco_hand/tests -v
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view
```

In VS Code, choose `.venv-mujoco/Scripts/python.exe` as the interpreter
while working on this package. The existing `.venv` runs the EEG
experiments. Root-directory execution makes both local packages available.

For a separate EEG waveform/frequency window alongside the hand, install
`requirements-mujoco-eeg.txt` and follow the
[synchronized EEG replay guide](../docs/eeg_hand_monitor.md). It covers original
Ofner replay and training-run-derived randomized signal demonstrations.

The downloader checks each upstream Git blob and records SHA-256 hashes.
The builder verifies those hashes before conversion. Downloads, generated
MJCF, the upstream MIT license and the asset manifest are saved in the
ignored `third_party/ruka_v2/` folder. The compiled MJCF contains local
mesh paths, so rebuild it after moving the project.

## Train and evaluate

The PPO training loop adapts the previous CPU policy's MLP setup, rollout
length, batch size, optimizer and command-conditioned observations to a
continuous finger action space. Training uses clean commanded poses.
The previous gripper's discrete-action weights have a different shape.
Evaluation checks emitted decoder commands and correct-command controls
against the same initial poses, with an always-HOLD reference.

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.train --steps 100000 --seed 0 --output outputs/ruka_v2/train_seed0
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.evaluate --policy outputs/ruka_v2/train_seed0/policy.zip --episodes-per-command 10 --output outputs/ruka_v2/clean_eval_seed0.json
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --policy outputs/ruka_v2/train_seed0/policy.zip
```

Training outputs include the checkpoint, seed, actual step count, asset
revision, model checksum and dependency versions. Use fresh output
directories. Default evaluation seeds start at 10000 and match across
decoded, oracle and HOLD controls.

## Use the current decoder

The Ofner decoder's held-out outputs use 0 for REST/HOLD, 1 for OPEN and
2 for CLOSE. `commands.load_decoder_trials` reads the emitted `output`
field and validates unique trial IDs and movement scores. The true
`label` is used only by the evaluator. The controller observation
contains joint state, servo targets and the emitted command.

The frozen hand-grasp module is `hand_grasp_reference9_car_v1`, documented in
[the frozen module contract](../docs/frozen_hand_grasp.md). It fixes the
nine-channel CAR, 8–30 Hz parent at 0.65 and early MRCP source/local blend
with 18 target calibration trials per class. The compatible historical
predictions used by the commands below are reproduced by the frozen version.
It scores runs 5–10 after calibration on earlier runs. Each saved trial
becomes a separate simulated episode. The file contains one decision per
trial and supplies no continuous acquisition timing.

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.evaluate --predictions outputs/ofner2017_child_pivots/02_few_shot/held_001/mrcp_early_blend_18.json --output outputs/ruka_v2/decoder_scripted_eval.json
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.evaluate --policy outputs/ruka_v2/train_seed0/policy.zip --predictions outputs/ofner2017_child_pivots/02_few_shot/held_001/mrcp_early_blend_18.json --output outputs/ruka_v2/decoder_ppo_eval.json
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --predictions outputs/ofner2017_child_pivots/02_few_shot/held_001/mrcp_early_blend_18.json
```

The first evaluation uses scripted position targets to verify the hand
and decoder interface. The second uses PPO. Their results report per-class
pose success, balanced success, expected-pose error and individual trials.
Keep the simulation training independent of held-out decoder predictions.
If those saved outputs are absent, reproduce the EEG experiments described
in [the child comparison guide](../docs/ofner_child_pivots.md).

## Reused project components

- The Gymnasium/PPO workflow and class-balanced evaluation come from
  `rl_policy/`.
- The EEG side supplies its calibrated OPEN/CLOSE/HOLD trial outputs and
  recorded train/calibration/test splits.
- Command hold semantics preserve prior targets, as established in the
  simulation command interface.
- The earlier `simulation/` directory contains the Isaac Lab experiments
  and run records.

The MuJoCo controller is simulation-only. The package imports asset
geometry from RUKA-v2 and uses MuJoCo's local physics API.

## Initial local checks on 2026-12-01

The URDF conversion loaded 21 joints and 21 actuators. Three command and
physics tests passed. The existing EEG and simulation test suite also
passed 66 tests and 8 subtests, with the optional CPU RL group skipped
in the EEG environment. The MuJoCo dependency check passed.

The scripted smoke test achieved the pose criterion for all three
commands. A first PPO pilot ran 20,224 steps and missed the OPEN/CLOSE
criterion. A second seed-0 pilot ran 100,096 steps. On ten clean-command
episodes per class, it reached 100% HOLD, 40% OPEN and 40% CLOSE success
(60% balanced success). These single-seed pilots establish a working
training and evaluation loop with substantial room for improvement.
The saved checkpoint is `outputs/ruka_v2/ppo_pose_100k_seed0/policy.zip`.

S001's 108 saved MRCP test decisions were also replayed with the scripted
controller. At evaluation seeds starting at 10000, per-class pose success
was 80.6% for true REST, 22.2% for OPEN and 19.4% for CLOSE. Correct-command
controls reached 100% in each class. The trial replay results describe
the combined effect of decoder errors, gate holds and the pose criterion.

Using the 100,096-step PPO checkpoint on those same S001 episodes yielded
86.1% REST, 11.1% OPEN and 13.9% CLOSE pose success. With correct commands
the same checkpoint reached 100%, 36.1% and 41.7%, respectively. Both
the policy and the decoder therefore contribute to failures in this
initial combined evaluation.
