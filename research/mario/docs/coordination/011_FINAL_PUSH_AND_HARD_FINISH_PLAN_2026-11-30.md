# 011 — Final Push & Hard Finish Plan (Nov 30 → Dec 2, 2026)

**Authors:** Angel Lemus & Mario Parales (`{al5939, mp53387}@my.utexas.edu`)  
**Status:** Proposed Bounded Final Plan (Hard Finish Line — Zero Scope Expansion After Execution)

## 1. Purpose & Hard Finish Commitment
This plan defines the exact final experimental and packaging steps before permanent project closeout on **December 2, 2026**:
1. **Workstream 1 (Local, ~45–60 min):** **Learned Causal Request Supervisor** on `BCICIV-1` (fitted strictly on Run 1 under `<= 3.0` false starts/`REST`-min; tested once on untouched `Runs 2–4` across both `Franka` `BC-RNN` and `Tesollo DG-5F` 240-start physics tables against `Frozen Leaky Accumulator`, `Single-Frame Threshold`, and `Blind Timing + Availability` controls).
2. **Workstream 2 (Cloud Linux RTX GPU — `RTX 4090` / `L40S`, ~2–3 hrs):** **Official `tesollodelto/tesollo_rl` (`Isaac-Tesollo-Rotate-v0`) 20-DoF `RSL-RL PPO` Dexterous Hand Training & EEG Gating** (`1,028` parallel GPU hands, `10,000` PPO iterations in NVIDIA Isaac Lab 2.3.2 / Isaac Sim 5.1, followed by matched `HOLD`-vs-`ROTATE` EEG replay evaluation and headless `.mp4` capture).
3. **Workstream 3 (Local, ~1.5 hrs):** **Single-Shot 10-Person Stieger Confirmation (`Task 008`)** post-Codex sign-off on `outputs/agent_bridge/007_receipt.md`, followed by final manuscript (`report/final_dec2/final_report_dec2.pdf`) and presentation (`report/presentation_checkpoint_2026-11-30/`) assembly.

**Hard Stop Rule:** Every workstream runs **once** under pre-declared evaluation rules. Positive, null, or negative comparisons against baselines are reported directly as measured, and all experimentation closes permanently on December 1 so December 2 is dedicated exclusively to final paper/presentation verification and rehearsal.
