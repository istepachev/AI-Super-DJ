# Paired subdivision attacks

The pitch-preserving Zhilin render checks both decks before the vocal handoff on a shared SYNC clock. Look for `paired_layer_alignment` on the transition. Its `paired_cells` counts usable witnesses from both sides. Each automatic edit records a sixteenth-note slot, deck, target frame, measured source and rendered offsets, peer offset and component checks. Offsets are signed samples relative to the control. Positive means late. A skip or an empty list does not certify acoustic alignment.

The clock selects a local search window. Independent stereo rises in the trimmed source and warped deck must match. A local PCM digest invalidates evidence after any intervening change. An isolated attack may move only with a corroborating peer. Repeated native offsets, sustained bass and detected foreground voice inhibit that move. A distinct late upper layer at the eighth note can move separately if the protected bass and midrange stay in place. The automatic path leaves quarter notes alone. Ordinary transition checks still run on the result.

## Reproducing a reviewed pair

A plan edge may supply `reviewed_layers` for exactly the same two float32 stereo overlap buffers and shared clock. Its `input` and `output` are the results of `paired_layers.pcm_key((a, b), output_frames, sample_rate)` before editing and on the independently approved output. Ordered `edits` contain `deck` (A or B), `slot`, `before` (integer offset), and `mode` (isolated, upper, mid or clap). Preserve review order because later filters can read earlier edits. The renderer refuses mismatched inputs, unsupported transitions and any differing output.

Exact replay can include decisions made by a listener about a masked or intentionally displaced hit. Automatic selection on other recordings is conservative and does not infer those decisions.
