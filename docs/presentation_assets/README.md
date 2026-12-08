# Presentation illustrations

These AI-assisted schematic images explain the hierarchy, selected hand electrodes, and feature representations. They are illustrations, not measured EEG maps or experimental plots.

- `hierarchical_hand_decoder_v1.png`: hand parent/child concept.
- `hierarchical_hand_wrist_decoder_v2.png`: hand and separate wrist decoder concept.
- `hand_eeg_9_channel_montage.png`: schematic positions of the nine selected hand channels; use the frozen registry for exact channel order.
- `csp_lda_riemannian_feature_spaces.png`: educational feature-space comparison. Its generic LOSO label does not describe the original same-participant PhysioNet baseline split.

Use [the frozen hand contract](../frozen_hand_grasp.md) and [dual-decoder interface](../mujoco_dual_bci.md) for implemented behavior. The frozen hand child has no additional confidence threshold or temporal smoothing. The separate hand/wrist modules are paired by the emulator; no automatic biological task selector is implemented.
