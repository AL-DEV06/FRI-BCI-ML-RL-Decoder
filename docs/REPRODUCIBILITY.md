# Reproducing the project

Use the repository root as the working directory unless following Mario's separately preserved snapshot. Keep new experiment outputs in new folders so frozen baselines remain unchanged.

## Environment and checks

| Task | Environment and dependencies | Verification |
|---|---|---|
| Original EEG baseline | Python 3.14.3; `requirements-lock.txt` | `.\.venv\Scripts\python.exe -m pytest -q` |
| Riemannian EEG experiments | EEG environment plus `requirements-riemannian.txt` | Root tests plus the experiment's independent audit |
| Optional offline cleaner | EEG environment plus `requirements-offline.txt` | Separate paired offline experiment; never substitute into the frozen causal reference |
| MuJoCo hand and CPU PPO | Separate `.venv-mujoco`; [installation guide](../mujoco_hand/README.md) | `.\.venv-mujoco\Scripts\python.exe -m unittest discover -s mujoco_hand/tests -v` |
| EEG visualization | MuJoCo environment plus `requirements-mujoco-eeg.txt` | [Replay guide](eeg_hand_monitor.md) |
| Mario's studies | His documented runtime, from `research/mario/` | [Research README](../research/mario/README.md) |

Root tests do not launch a full EEG experiment or download all datasets. Optional dependency groups may skip. MuJoCo integration tests require the downloaded RUKA model and local frozen decoder artifacts; a fresh checkout cannot claim those checks passed until prerequisites are restored. The CI workflow runs the root CPU suite with the full root test dependencies, not GPU training or artifact-dependent replay.

The full root suite uses `requirements-test.txt`, which includes the pinned baseline, Riemannian and offline-cleaning dependencies. Some Ofner modules import cleaning helpers even when the cleaner is disabled; installing these dependencies does not enable noncausal processing in the frozen pipeline.

## Data and assets

| Material | Source and availability |
|---|---|
| PhysioNet baseline subset | The previously authorized 15 EDFs are tracked; see [attribution, checksums and loader instructions](../data/physionet/README.md). |
| Ofner2017 imagery | Downloaded separately by the [Ofner workflow](ofner2017.md); not included in Git. Protocol and classes come from the original source. |
| PerezBlanco2026 | Original Figshare source, metadata and verification described in [the wrist guide](perezblanco_wrist.md); not included in Git. |
| RUKA-v2 meshes and model | Download/build through `python -m mujoco_hand.assets --download --build` in the MuJoCo environment; pinned upstream revision and license recorded by the downloader. |
| Frozen decoder models and predictions | Local `outputs/hand_grasp_reference9_car_v1/` and wrist artifacts referenced by the configs. Reproduce through the corresponding experiment guides or restore an authenticated copy. Summary JSON is insufficient to run the emulator. |
| Trained PPO checkpoints and tick logs | Local `outputs/mujoco_dual_bci_rl_20261202/`; excluded from Git. Curated metrics, verification and configuration are published under [research/angel](../research/angel/README.md). |

Public data and third-party robot assets retain their own licensing and citation requirements. Do not treat repository access as a replacement for those terms. The wrist guide records the source licensing discrepancy explicitly.

## Reproduce the frozen hand result

Read [the contract](frozen_hand_grasp.md) and [montage experiment](ofner_montage.md) before running. Preserve the nine-channel order, selected-channel CAR, causal filter state, donor/target split, six REST trials, 18 active trials per class, and 0.65 parent threshold. The frozen registry is an integrity contract; changing its paths or hashes is not a new experiment. Use a separate output and registry for changes.

For existing local artifacts, use the read-only verification commands documented by the hand and wrist guides. Avoid legacy audit routines that rewrite reports. Compare trial IDs and metric denominators as well as headline BA.

## Reproduce control experiments

Follow [the CPU benchmark commands](mujoco_dual_bci_rl.md). First restore frozen decoder artifacts and build the RUKA assets. Each run requires a fresh output folder. Save the code revision, dependency versions, seeds, config, checkpoint hashes, and matching normalization statistics. Best and final models each require their own normalization file.

The tracked evidence is a compact snapshot of the completed pilot. Full raw tick logs are needed to repeat the independent recomputation; the published verification JSON records the original check and is not a fresh re-execution.

## Course submission

If Gradescope offers GitHub submission, select the reviewed branch containing the intended code. If using ZIP upload, package source, configs, tests, documentation, requirements and the report source. Exclude `.git`, `.venv*`, caches, raw downloads, generated MJCF, checkpoints and full logs. Follow assignment-specific submission instructions and identify the exact commit. A private repository link alone requires the grader to have access; an uploaded code snapshot is directly reviewable.
