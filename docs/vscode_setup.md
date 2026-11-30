# Run the tested environment in VS Code

This guide covers the CPU-based EEG decoder. Isaac Lab, robot drivers, a GPU,
and EEG hardware are not needed for this milestone.

## 1. Open the project folder

Clone the repository or check out the shared review branch, then use
**File > Open Folder** to open that checkout's root. On Angel's current PC it is:

```text
C:\Users\Angel Lemus\Documents\ChatGPT\EEG to Pros via ML and RL
```

The Explorer should show `eeg_decoder`, `configs`, `tests`, and `README.md` at
the top level. Do not open only `eeg_decoder` or an individual Python file.

The recommended extensions are **Python**, **Pylance**, and **Python Debugger**,
all published by Microsoft. Install the workspace recommendations on a new PC.
The workspace's extension recommendations help a new checkout find them.

## 2. Select the project Python

Press **Ctrl+Shift+P**, choose **Python: Select Interpreter**, then select the
project's `.venv`. If it is not listed, choose **Enter interpreter path** and
browse to `.venv\Scripts\python.exe` inside your checkout. Angel's current path is:

```text
C:\Users\Angel Lemus\Documents\ChatGPT\EEG to Pros via ML and RL\.venv\Scripts\python.exe
```

An existing project environment can be reused. For a fresh checkout, create it
using the instructions below before selecting the interpreter.

The workspace supplies `.venv` as its default interpreter location, but VS Code
can remember an earlier selection. Explicitly selecting it once avoids that
ambiguity. Open a new terminal after changing the selection.

## 3. Verify the environment and data

Choose **Terminal > New Terminal**. From the root folder, run:

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.version)"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/verify_shared_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

Expect the interpreter path in your checkout, no broken requirements, all 15
shared recordings verified, and passing tests. Pytest includes the CPU-only
simulation tests. Optional cleaning and CPU RL test groups skip when their
dependencies are absent. These are software/data-integrity
checks, not evidence of useful EEG decoding performance.

The explicit executable path works without activating PowerShell scripts or
changing your system execution policy.

## 4. Run the baseline

In the same terminal:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder run --config configs/baseline.json
```

This prepares the included recordings, trains CSP/LDA, and evaluates the fixed
held-out recording split. It reuses the local data; missing recordings require
internet access. Rerunning overwrites generated files in `outputs/baseline`.
Preserve a separate output directory in a new config for a different experiment.

Open these files in VS Code afterward:

- `outputs/baseline/results.md`: summary and per-person scores.
- `outputs/baseline/diagnostics.png`: confusion matrix and spectral plot.
- `outputs/baseline/test_predictions.json`: held-out-window predictions.

The current baseline is near chance. Successful execution confirms the workflow
runs; it does not mean the decoder is ready to control a robot.

## 5. Use the VS Code shortcuts

- **Terminal > Run Task**: choose **EEG: Verify dataset**, **EEG: Run tests**,
  or **EEG: Run baseline**.
- **Run and Debug**: select **EEG: Run baseline**, then press **F5**. You can
  place breakpoints inside `eeg_decoder/baseline.py` before starting.
- **EEG: Train prepared data** only retrains/evaluates an existing preparation;
  run the full baseline first if no prepared files exist.
- The **Testing** sidebar discovers the pytest tests after interpreter selection.

The tasks and debugger explicitly use the workspace's virtual environment and
run from the project root, independently of terminal activation.

## A fresh checkout or another computer

Install Python **3.14.3** and VS Code, open the new checkout's root folder, then
run the following there. Use `py -0p` to inspect installed Python versions first;
`py -3.14 --version` must show 3.14.3 for exact reproduction.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Select that checkout's `.venv\Scripts\python.exe`, then follow the verification
steps above. Dependency installation needs internet access. Do not copy a virtual
environment between folders or computers; recreate it at the destination.
`requirements.txt` provides version ranges, whereas `requirements-lock.txt`
records the versions used in the tested Windows environment.

For the offline cleaning experiment, install `requirements-offline.txt` into
this environment. For covariance-model comparisons use `requirements-riemannian.txt`.
The simulator-independent tests work through the root `pytest.ini`. For command
line replay tools, install `simulation` with
`python -m pip install -e simulation --no-deps`. Isaac Lab GPU execution uses
its own Python 3.12 runtime, documented in `simulation/README.md`.

## Troubleshooting

| Symptom | Check |
|---|---|
| `No module named mne` or another dependency | Confirm the command uses this project's `.venv\Scripts\python.exe`. Install the lock file only if this is a new/incomplete environment. |
| `No module named eeg_decoder` or missing config | Open the project root and run the module command from there. |
| Imports fail when running one Python file | Use the baseline task or `python -m eeg_decoder run`, not **Run Python File** on `baseline.py` or `__main__.py`. |
| PowerShell blocks activation | Use the explicit executable commands above; no activation-policy change is needed. |
| VS Code still shows a different Python | Run **Python: Select Interpreter** again. Workspace defaults do not replace a previously remembered choice. |
| Recording verification fails | Check which file is missing/modified before training. Restore/download the documented source subset; do not bypass its checksums. |

## VS Code references

- [Python environments](https://code.visualstudio.com/docs/python/environments)
- [Python settings and interpreter defaults](https://code.visualstudio.com/docs/python/settings-reference)
- [Python testing](https://code.visualstudio.com/docs/python/testing)
- [Python debugging](https://code.visualstudio.com/docs/python/debugging)
- [Tasks](https://code.visualstudio.com/docs/debugtest/tasks)
