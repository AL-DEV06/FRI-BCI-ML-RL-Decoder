# Project reader guide

This guide gives professors and technical reviewers a short route through the problem, implementation, evidence, and limitations.

## Read the project in ten minutes

1. Read the [overview and result table](../README.md). The objective is a small EEG intent vocabulary for simulated hand control.
2. Inspect the [frozen hand contract](frozen_hand_grasp.md). Follow the parent gate, calibration split, child blend, and HOLD decision.
3. Read the [results summary](RESULTS.md), including false activations and withheld movements. Accuracy alone does not describe the command stream.
4. Inspect the [dual-decoder interface](mujoco_dual_bci.md) and [controller benchmark](mujoco_dual_bci_rl.md). The emulator pairs independently recorded hand/wrist outcomes.
5. Use the [final report](../reports/final_report/README.md) for the complete research narrative, or [Mario's walkthrough](../research/mario/MARIOS_RESEARCH_WALKTHROUGH.md) for his separate studies.

## Follow the implementation

| Question | Files |
|---|---|
| How are labeled windows and the original baseline formed? | [`eeg_decoder/baseline.py`](../eeg_decoder/baseline.py), [`configs/baseline.json`](../configs/baseline.json) |
| How are rest alignment and participant calibration evaluated? | [`eeg_decoder/ofner_calibration.py`](../eeg_decoder/ofner_calibration.py), [`eeg_decoder/ofner_child_pivots.py`](../eeg_decoder/ofner_child_pivots.py) |
| How was the final channel montage chosen? | [`eeg_decoder/ofner_montage.py`](../eeg_decoder/ofner_montage.py), [montage report](ofner_montage.md) |
| What exactly is frozen? | [`configs/hand_grasp_reference9_car_v1.json`](../configs/hand_grasp_reference9_car_v1.json), [`scripts/freeze_hand_grasp.py`](../scripts/freeze_hand_grasp.py) |
| How is wrist decoding kept separate? | [`eeg_decoder/perezblanco_wrist.py`](../eeg_decoder/perezblanco_wrist.py), [wrist protocol](perezblanco_wrist.md) |
| What reaches the controller? | [`mujoco_hand/dual_eeg_sampler.py`](../mujoco_hand/dual_eeg_sampler.py), [`mujoco_hand/dual_bci_env.py`](../mujoco_hand/dual_bci_env.py) |
| How does the simple controller work? | [`mujoco_hand/classical_bci_controller.py`](../mujoco_hand/classical_bci_controller.py) |
| How are PPO and fair comparisons implemented? | [`mujoco_hand/train_dual_bci_rl.py`](../mujoco_hand/train_dual_bci_rl.py), [`mujoco_hand/eval_dual_bci.py`](../mujoco_hand/eval_dual_bci.py) |

## Run or assess the code

Use [reproduction instructions](REPRODUCIBILITY.md) for environment choices and required data. A source checkout supports code inspection and software tests; full research replay also requires the frozen local predictions and downloaded assets. Read [curated evidence](../research/angel/README.md) without downloading raw EEG or training policies.

Root `pytest` targets the shared implementation. Mario's snapshot has its own environment and working directory, documented in [his README](../research/mario/README.md). Preserve those paths to prevent one `eeg_decoder` package from shadowing the other.

## Contributions and remaining work

The completed root path includes causal EEG preprocessing, disjoint run-based calibration/evaluation, a frozen hierarchical decoder contract, participant and gate-level metrics, integrity audits, a MuJoCo command interface, and paired controller evaluation. The negative PPO result is part of the research contribution.

Future confirmation requires participants who did not inform development. Useful control also requires better intent discrimination and evaluation with real continuous feedback. The current benchmark does not establish those outcomes.
