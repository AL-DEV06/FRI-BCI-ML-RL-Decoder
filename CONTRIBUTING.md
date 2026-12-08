# Shared development

Start from the latest shared state and use a feature branch.

```powershell
git fetch origin
git switch main
git pull --ff-only origin main
git switch -c codex/short-task-name
```

Commit focused changes and open a pull request into `main`. Review incoming
commits before merging and preserve both contributors' changes. Use ordinary
merge commits when integrating existing feature branches. Keep published
history and collaborator access intact. See `AGENTS.md` for the repository rules.

## Repository layout

| Folder | Purpose |
|---|---|
| `eeg_decoder/` | Baseline, decoder comparisons, offline cleaning and replay evaluation |
| `mujoco_hand/` | Primary RUKA MuJoCo environments, controllers and CPU PPO benchmark |
| `reports/` | Editable final report sources |
| `research/angel/`, `research/mario/` | Curated evidence and separately preserved partner studies |
| `configs/` | Reproducible baseline and experimental settings |
| `tests/` | Decoder and optional CPU RL tests |
| `scripts/` | Dataset integrity and EEG inspection tools |
| `simulation/` | Mario's Isaac Lab scaffold, command contracts and replay tools |
| `rl_policy/` | Earlier CPU PyBullet grasp/hold prototype |
| `docs/` | Setup, research protocols, literature and recorded findings |
| `data/physionet/` | Previously authorized, attributed 15-recording subset |
| `outputs/` | Local generated models, logs, figures and experiment results |

The tracked dataset is a documented exception. Keep additional downloads,
virtual environments, generated outputs, credentials and caches out of commits.
Check `git diff --cached --stat` and `git diff --cached --check` before committing.

## Environments and checks

For the tested decoder environment, create `.venv` and install
`requirements-lock.txt`. Add `requirements-offline.txt` for the experimental
cleaner or `requirements-riemannian.txt` for covariance comparisons. Run from
the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/verify_shared_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

Pytest includes simulator-independent tests in `simulation/tests` through its
source path. The two CPU RL tests require `requirements-rl.txt` and skip when
those optional dependencies are absent. The cleaning tests similarly require
the offline dependencies. Report skipped groups with test results.

Use the separate Isaac Lab runtime described in `simulation/README.md` for GPU
training. The pinned simulator uses Python 3.12. Root decoder environment
reproduction uses Python 3.14.3. Record the Git revision, settings, dependency
versions, seed and output directory for experiments.

Keep the original causal CSP/LDA baseline fixed. Treat the cleaner as a paired
offline experiment. Participants 1-10 have inspected results across the shared
history. Freeze a new confirmation protocol before opening another cohort.

The current combined handoff is in `docs/integration_handoff.md`.

For the current reviewer route and environment prerequisites, see [the reader guide](docs/START_HERE.md) and [reproduction guide](docs/REPRODUCIBILITY.md). Curated evidence is copied into `research/angel/` with a SHA-256 manifest; full `outputs/` trees remain ignored. Do not move source packages for presentation purposes because commands and imports rely on their paths.
