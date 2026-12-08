# EEG Intent Decoding and Robotic Hand Control

A research benchmark connecting public EEG recordings, hierarchical intent decoding, and simulated robotic hand control. Built with MNE, scikit-learn, pyRiemann, MuJoCo, and Stable-Baselines3.

**Main finding:** participant calibration helps fine hand-movement decoding, but substantial uncertainty remains. In our CPU simulation pilot, a simple EMA + PD controller outperformed both tested PPO policies. The project documents those limits alongside the implementation and reproducible protocols.

[Start here](docs/START_HERE.md) · [Results and limitations](docs/RESULTS.md) · [Final report source](reports/final_report/README.md) · [Setup](docs/vscode_setup.md) · [Contributing](CONTRIBUTING.md)

## System overview

```mermaid
flowchart LR
    A[Ofner hand imagery] --> B[REST vs ACTIVE gate]
    B --> C[OPEN / CLOSE child]
    D[PerezBlanco wrist execution] --> E[Separate REST vs ACTIVE gate]
    E --> F[Four wrist directions]
    C --> G[Saved trial outcomes]
    F --> G
    G --> H[Empirical command sampler]
    H --> I[EMA + PD or PPO controller]
    I --> J[RUKA-v2 hand in MuJoCo]
```

Each decoder emits HOLD when its parent score is below 0.65. The hand and wrist datasets contain different people and different tasks: motor imagery for the hand, motor execution for the wrist. Their outcomes are paired in an offline emulator; there is no learned selector between the decoders or single live EEG stream.

## Recorded results

| Experiment | Protocol | Main result |
|---|---|---|
| Frozen hand decoder | Five Ofner participants; donor training plus target calibration; disjoint target evaluation runs | 56.4% OPEN/CLOSE child BA; 44.4% three-state system BA |
| Separate wrist decoder | Five PerezBlanco participants; four active classes plus REST | 48.0% child BA; 35.3% five-state system BA |
| CPU controller benchmark | 300,000 steps per PPO variant; 100 paired evaluation episodes per controller/mode | EMA + PD return −4.711; native PPO −13.324; synergy PPO −10.447 |

BA means balanced accuracy: the mean recall across classes. Higher episode return is better. These rows use different tasks and metrics and should not be ranked against one another. The hand decoder held 61.4% of true movements and falsely activated on 16.1% of REST trials. The EEG cohorts informed development; simulation evaluation holds out random seeds, not new people. See [full interpretation and evidence](docs/RESULTS.md).

## Choose a starting point

| Goal | Entry point |
|---|---|
| Understand the project in ten minutes | [Reader guide](docs/START_HERE.md) |
| Inspect the finalized hand algorithm | [Frozen module contract](docs/frozen_hand_grasp.md) and [registry](configs/hand_grasp_reference9_car_v1.json) |
| Follow the separate wrist experiment | [Wrist protocol and results](docs/perezblanco_wrist.md) |
| Set up the decoder environment | [VS Code guide](docs/vscode_setup.md) |
| Run the hand simulator | [MuJoCo installation and commands](mujoco_hand/README.md) |
| Inspect the 80-observation / 20-action interface | [Dual-decoder environment](docs/mujoco_dual_bci.md) |
| Reproduce controller training and evaluation | [CPU benchmark guide](docs/mujoco_dual_bci_rl.md) |
| Review Mario's independent studies | [Mario's research walkthrough](research/mario/MARIOS_RESEARCH_WALKTHROUGH.md) |
| Trace earlier baselines and ablations | [Experiment history](docs/experiment_history.md) |

## Quick start on Windows

Run commands from the repository root. The decoder and simulator use separate environments. No EEG hardware is required.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q
```

This checks the root decoder and simulator-independent contracts, including covariance and offline experiment helpers; optional RL packages may cause skips. The requirements file includes the pinned decoder environment, tested with Python 3.14.3. Follow the [MuJoCo guide](mujoco_hand/README.md) for the separate control environment. Frozen models and full experiment outputs are additional prerequisites for replay and benchmark commands; the [reproduction guide](docs/REPRODUCIBILITY.md) explains what a fresh checkout contains.

To run the original PhysioNet CSP/LDA baseline:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder run --config configs/baseline.json
```

The documented [15-recording PhysioNet subset](data/physionet/README.md) is tracked with attribution and checksums. Ofner and PerezBlanco downloads, generated models, and logs remain outside source control.

## Repository map

| Path | Contents |
|---|---|
| `eeg_decoder/` | Causal preprocessing, baseline models, calibrated hierarchies, experiments and exporters |
| `mujoco_hand/` | RUKA asset conversion, control environments, replay, controllers and PPO benchmark |
| `configs/` | Versioned protocols, model contracts and experiment settings |
| `tests/`, `simulation/tests/`, `mujoco_hand/tests/` | Decoder, command-contract and simulator checks |
| `research/angel/` | Curated frozen hand and CPU benchmark evidence with source hashes |
| `research/mario/` | Mario's preserved research implementation and release links |
| `reports/final_report/` | Editable final report LaTeX and required figure |
| `docs/` | Setup, protocols, results, literature and presentation figures |
| `simulation/`, `rl_policy/` | Earlier Isaac Lab and PyBullet development paths |
| `scripts/` | Data verification, analysis and artifact audits |

## Contributors and scope

Angel Lemus ([AL-DEV06](https://github.com/AL-DEV06)) and Mario ([Mohnclizzy](https://github.com/Mohnclizzy)) share this research repository. The root implementation contains Angel's calibrated hand/wrist decoder and MuJoCo benchmark path. Mario's independently preserved experiments, EEGNet work, and robot studies are indexed under [research/mario](research/mario/README.md).

This is an offline research and simulation project. It has no hardware validation or demonstrated closed-loop human control. Independent joint servos simplify the RUKA mechanism; self-collision is disabled. A scripted or synthetic-signal demonstration establishes presentation/software behavior, not EEG decoding performance.

Public datasets, dependencies, and upstream robot assets retain their own terms. See the [data and artifact guide](docs/REPRODUCIBILITY.md) and [literature summary](docs/literature_reference_summary.md) for attribution. Repository visibility and collaborator permissions are managed separately from these source changes.
