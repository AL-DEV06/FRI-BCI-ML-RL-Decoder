# Colab connection and campaign handoff

Updated November 28, 2026. Intended recipient: Antigravity or the next Codex coordinator.

## Objective and ownership

Connect the terminal to Mario's existing A100 Colab runtime, complete the prepared Task 006B v2 campaign, and recover the results for independent review. Mario wants minimal manual notebook work and has authorized proceeding with remote access and this campaign. Antigravity owns implementation and execution repairs. Codex owns scientific review, confirmation-protocol decisions, and manuscript synthesis.

The latest request is to deliver this handoff. This document records the stopping point; it does not claim remote execution has begun.

## Immediate state: authentication succeeded; runtime attachment remains

- Colab CLI `0.8.0` is installed in WSL distribution `Ubuntu-24.04` using `uv tool install google-colab-cli`.
- WSL user is `mario`. Executable: `/home/mario/.local/bin/colab`. Isolated Python: `/home/mario/.local/share/uv/tools/google-colab-cli/bin/python`.
- `gnome-keyring` was installed and its SecretService daemon started. User completed the password dialog. A subsequent read showed the Default collection unlocked.
- User completed Google's browser authorization and supplied a one-time authorization code. It was submitted to the waiting CLI successfully. Do not copy that code from conversation history into files, logs, or another login attempt.
- Authentication was independently exercised again by a subsequent CLI command without another sign-in prompt.
- The successful `colab sessions` output was:

```text
[?] gpu-a100-s-ass1c0-13vf0gx82djjx | Hardware: A100 | Shape: Standard | Variant: GPU
```

- The existing Edge notebook was observed connected to A100, with an empty code cell, under the same Google account used for CLI login:
  `https://colab.research.google.com/drive/1cqz91E-0Cs4Du-kV_MII2ltQWNiRofd0`
- Attempting `colab status -s gpu-a100-s-ass1c0-13vf0gx82djjx` returned `Session ... not found`.
- **Verified explanation from installed client code:** `colab sessions` lists backend assignments and prints `?` when an assignment has no local friendly-name mapping. `status -s` and `get_session()` look up a local `SessionState` by name. `sync_sessions()` does not automatically import an existing browser-created assignment when the local store is empty. The endpoint string is therefore not automatically a valid session name.
- No remote shell or remote Python execution has succeeded yet. No new runtime was provisioned. Do not terminate the existing A100 to solve a local naming problem.

## Next operator steps

1. Run `wsl --exec sh -lc 'colab sessions'` to verify current backend state. The recorded endpoint may have expired. If keyring is locked after a restart, let Mario unlock it directly.
2. Resolve attachment to the existing assignment using the installed client's actual API. Inspect the files below. Prefer a documented attach/import mechanism if available. If a small local adapter is needed, populate the normal `SessionState` from the authenticated assignment response and use the client's owner-only state store. Keep proxy tokens out of terminal output and repository artifacts. Do not invent an endpoint, token, URL, or kernel ID.
3. Read-only connection proof should report GPU model, available host RAM, free runtime disk, Drive mount status, and any existing campaign process. Avoid launching a second campaign process if one is already running.
4. Try `colab exec` on the attached session. SSH is optional for launching this Python campaign. Google documents that SSH may be unavailable on some runtimes. If SSH fails, establish whether remote Python execution works before considering a replacement runtime.
5. Mount Drive at `/content/fri_drive` if needed through the CLI's supported Drive workflow. Any Google consent prompt may require Mario's interaction.
6. Launch the verified v2 entry point in a fresh remote Python process and preserve its output durably. Use existing resume behavior after interruption. Monitor preparation, all 12 training jobs, and all four evaluations through completion or a specific reproducible blocker.

Installed client source directory:

```text
/home/mario/.local/share/uv/tools/google-colab-cli/lib/python3.13/site-packages/colab_cli/
```

Relevant files: `commands/session.py` (`sessions_command`, `status`, creation logic), `common.py` (`get_session`, `sync_sessions`, proxy refresh), `state.py` (`SessionState`, `StateStore`), `client.py`, and `runtime.py`.

CLI usage already checked:

```text
colab exec -s NAME -f SCRIPT --timeout SECONDS
colab ssh -s NAME -- COMMAND ARGUMENTS
colab drivemount -s NAME /content/fri_drive
```

`colab exec --timeout 0` disables its no-output timeout. Bare `colab ssh` and some SSH modes may create a new runtime when no matching local session exists. Resolve attachment before using those modes.

Official references:
- https://github.com/googlecolab/google-colab-cli
- https://github.com/googlecolab/google-colab-cli/blob/main/docs/06_ssh_access.md

## Verified launcher delivery

Repository:

```text
C:/Users/mario/.gemini/antigravity/scratch/FRI-BCI-ML-RL-Decoder-Personal
branch: codex/robot-learning-design
HEAD: 22397704e71c98c4e97907fde30eaf5f1931530d
```

The v2 changes are local additions/modifications beyond that commit. The versioned bundle carries those changes. Preserve the dirty working tree and stage explicit paths only when publishing reviewed work.

Read `AGENTS.md`, `docs/AGENT_WORKFLOW.md`, `docs/coordination/006B_V2_SINGLE_COMMAND_LAUNCH.md`, and `outputs/agent_bridge/006B_receipt.md`.

- Local start script: `outputs/agent_bridge/START_006B_V2.py`.
- SHA-256: `cb6dcc6b3b6a51405337eab33a48da2985fcc3ec4dd2939a5e638e251c06fec4`.
- Codex already uploaded it to `MyDrive/FRI_BCI/START_006B_V2.py` and fetched metadata to verify the upload. Drive ID: `1LWGTsUeyiGrZTeKIfB0AQfMNMrsC78Po`.
- It can reconstruct v2 using the existing Drive archive `FRI_006B_COLAB_UPLOAD.zip`, SHA-256 `b747056be7f27ffc8ba6467d106fcea1a30898da8f25b3ba1cf17407ffc400a0`, plus its embedded delta.
- Optional local full v2 archive: `outputs/agent_bridge/FRI_006B_V2_COLAB_UPLOAD.zip`, SHA-256 `c93b69fad174df15c37e9c9a8329de51a9d8aa67d16ca870380827b6f2aca61c`. Its upload is unnecessary when the original archive is available.
- A fresh subprocess avoids Jupyter argument leakage and previously imported v1 modules. Bare `runpy.run_path(..., run_name='__main__')` inherits notebook arguments and is unsuitable here. Codex tested explicit `main([])` with simulated Jupyter arguments successfully.

Remote command after Drive is mounted:

```bash
python -u /content/fri_drive/MyDrive/FRI_BCI/START_006B_V2.py
```

Notebook fallback, if terminal attachment cannot be established:

```python
from google.colab import drive
import os, subprocess, sys
if not os.path.ismount('/content/fri_drive'):
    drive.mount('/content/fri_drive')
subprocess.run([
    sys.executable, '-u',
    '/content/fri_drive/MyDrive/FRI_BCI/START_006B_V2.py',
], check=True)
```

## Campaign and recovery facts

- Last verified preparation inventory: 250/500 cached shards, 99/500 verified in the original stopped run. Check live state before reporting these as current.
- Original failure was **`S21_Session_1.npz`**. An earlier Codex repair cell incorrectly used `S1_Session_1`; do not reuse it.
- Antigravity traced the failure to a dev-only ingest overwriting the shared shard ledger and omitting 111 existing source-shard records. V2 repairs entries using three historical checkpoint manifests and recomputed file/provenance checks. It merges subsequent ledger updates and quarantines interrupted non-pilot artifacts.
- Campaign uses 416 source sessions from 44 people and 84 development sessions from eight people.
- Four recipes, each with seeds 0/1/2: A small 20k, B small 100k, C wide 20k, D wide 100k. Small f1/f2 = 8/16, wide = 32/64. Effective batch 256, two-second binary UD task, fixed final checkpoints and equal personal adaptation allowance.
- Total maximum: 12 source jobs, 720,000 updates, four detailed development evaluations with architecture-matched scratch baselines.
- Durable root: `MyDrive/FRI_BCI/phase2_capacity_budget_006B_v2/`.
- Completion requires verified checkpoints, evaluation artifacts and `comparison_summary.json` / `.md`. Terminal marker: `CAMPAIGN 006B COMPLETE`.
- Last confirmed execution status: 0/12 new source jobs. No training was launched by the SSH/authentication work.
- Antigravity reported 35 passing tests. Codex independently ran `tests/test_campaign_006b_v2.py`: 6 passed. The observed `006B_v2_verify.log` contained 15 passed and 1 deselected, so confirm combined-suite logs before repeating the 35/35 claim. Remote full-campaign execution remains unverified.

## Evidence already independently reviewed

Detailed pilot records are local in `results/phase2_v2_detailed_eval_2026-11-23/`. Codex checked all six manifest output hashes and independently reaggregated 294,600 trial rows through session, seed, participant, and equal-participant cohort means.

| Method | Development AUC |
| --- | ---: |
| Classical | 0.644249 |
| Scratch EEGNet | 0.688307 |
| Four-source pretrained | 0.689587 |
| Thirteen-source pretrained | 0.714168 |

Thirteen-source gain over scratch: 0.0258606, positive in 7/8 participants. Zero reserved-participant rows were present. This supports proceeding with the declared campaign.

These outcomes measure cued, cross-day MI versus deliberate-relaxation classification conditional on eligibility at +3999 ms. The endpoint excludes early-ended trials. Matched 1s/2s comparisons change both timing and window length. Visible-cue diagnostics do not eliminate visual/feedback confounds. These AUC results have not established improved continuous request timing or robot outcomes.

## After campaign completion

1. Antigravity supplies compact per-participant/seed results, contrasts A versus pilot, B-A, D-C, C-A, D-B, measured compute, hashes, and a receipt of at most 250 words.
2. Codex reviews the evidence and freezes model/comparator selection and the confirmation protocol before reserved evaluation. Include the expanded A/B/C/D candidate set explicitly.
3. Antigravity implements and verifies the confirmation runner, then executes only after the protocol freeze is reviewed. Keep all three seeds and report all ten reserved participants, including unscorable cases.
4. Integrate the completed PhysioNet and BCICIV robot studies with the new endpoint results into report, slides, reproducible figures/tables, recovery manifests, and a reviewed release.
5. The 84-session stream-feasibility audit can proceed alongside this work. Continuous-controller development and new robot-policy training are follow-up decisions. They do not block the current campaign or paper.

Reserved participants: `[5, 6, 15, 18, 20, 27, 28, 34, 50, 54]`. Access remains deferred until the confirmation protocol is frozen. Do not report a positive result, a complete run, or a successful SSH connection without measured evidence.
