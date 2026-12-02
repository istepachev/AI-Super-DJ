# Transition pipeline V3 — retained algorithms and tested extension modules

This source-only handoff records the performance and transition research from
November–December 2026. No source recordings, generated audio, user-specific
playlists, historical production receipts, workstation configuration, personal
paths or one-off cleanup/restart scripts belong in this repository.

## Algorithm contract

1. Select the track order once; harmony/Mood/Fuzzy ordering is independent of
   the transition fallback ladder. Preserve chapter/phrase and locked CUE
   constraints.
2. Before expensive DSP, use locally scoped source and pair geometry indexes
   to reject **only** proven unnecessary or impossible candidates. Unknown,
   edited timelines, unsupported clocks and ambiguous recognition remain on
   the original verification path. A memo entry is not audio acceptance.
3. Use exactly one physical attempt per applicable ordered variant. Each
   proven skip and actual attempt is durable. A service failure retains the
   same attempt, not a musical rejection. The native switch is permitted only
   when every earlier rank is accounted for.
4. Require the original measured attack, energy, vocal, continuity and complete
   export gates. The 3 ms timing tolerance is unchanged. Reuse artifacts only
   with all required exact contexts and verified identities. Never substitute
   a nominal map or risk score for an actual acoustic observation.

`catalogue.py` loads and verifies the exact source-independent 246-rank
catalogue from the base tree and the recorded extension hash. It preserves
the 241 preceding variants, adds the four reviewed routes, and retains the
native switch as rank 246; this loader does not perform acoustic work.

## Contents

| Area | Source |
| --- | --- |
| Native analysis and CUE candidates | `../transition_index_v1/` |
| Accurate sample maps and measured attack families | `attack_timing_exact.py`, `attack_sample_match.py`, `attack_anchor_varispeed.py`, `fresh_precise_timing.py`, `percussion_index.py` |
| Pair-local geometry | `cue_matrix.py`, `pair_geometry_v3.py`, `combined_cue_v3.py`, `source_chapter_bounds.py`, `generalized_chapter_sweep.py`, `incoming_nominal_ceiling.py` |
| Source preflight and cheap prefix rejection | `source_preflight_v3.py`, `nominal_beat_prefix.py`, `attack_feasibility.py`, `exact_cue_precheck.py`, `source_context.py` |
| One-attempt protocol | `strict_ladder.py`, `journal.py`, `verdict_journal_v3.py`, `projected_switch_integrity.py` |
| Verified source/effect reuse | `effect_reuse_v3.py`, `work_reuse.py`, `native_store.py` |
| Qualified difficult routes | `qualified_echo_recipes.py`, `qualified_echo_ladder.py`, `rhythm_loop_effect.py`, `reviewed_effect_catalogue.py`, `continuation_effects.py` |
| Experimental explicit phrase Bass Swap | `phrase_bass_swap.py`, `phrase_bass_swap_ladder.py`, [contract](PHRASE_BASS_SWAP.md) |
| Timing, metadata and resumption | `exclusive_stage_meter_v3.py`, `registry_projection_v3.py`, `resume_verified_v3.py`, `sequential_segments.py` and lifetime helpers |
| Post-build learning | `learning_summary_v3.py`: forecast, actual verified audio outcomes, censored prechecks/service failures and time per method |

The reviewed echo variants are frequency-selective echo, loop + echo, and
vocal-aware echo. Their qualification was for the checked transition
configuration, not universal suitability of all music. Bass Swap is an
**explicit experimental candidate**, not automatic: the prototype passed
technical checks, but the automatic verse/chorus boundary qualification is
not established. Preserve the catalogue's `phrase_swap_automatic=False`.
Anchor varispeed also changes pitch and is restricted to its explicit bounded
recipe; it is not the standard pitch-preserving stretch repair.

## Integration boundary

These are checkout-level optional components, not a replacement of the standard
`superdj make` entry point. The exercised V3 production adapter used a frozen
finite-search driver and separate native engine. The personal task launcher,
exact private driver snapshots and old task-specific transformation inputs
are intentionally not included. `pipeline_v3_release.py` preserves the guarded
source-only transformation with caller-supplied reviewed template; its dry
compilation was reverified on the retained 136-file code snapshot without
launching an audio producer. Several adapter functions require that
reviewed runtime and its pinned interfaces (for example `finite_search`,
`geometry_base`, `renderer_factory`, `frozen_render`, the native engine, and
archive/authority helpers) supplied by an explicitly admitted caller. The
general algorithm modules and their portable tests can run without those
historical data. Do **not** disable contract checks, mechanically change SHA
pins, or pretend the standard CLI now runs the full 246-rank extension.

The repository normally uses LF. `.gitattributes` explicitly preserves the
exact tested CRLF checkout bytes of the applicable pinned kernels, without
changing their semantic source or any pin. Exact source/AST compatibility
must still be independently established before enabling an adapter on another
runtime. A mismatch fails closed; it is not authority to manufacture a pin.

Changes in `superdj/` additionally retain the bounded measurement index,
exact verified-result/context retention, finishing-only checkpoints, storage
race handling and timing instrumentation. The ordinary quality gates and
resource limits remain in place. Explicit mastering highpass bypass and
explicit solo-duration policy are opt-in, not new defaults.

## Reproducible checks

From a repository checkout using the standard test dependencies:

```sh
python -m pytest -q tests/test_transition_v3_portable.py tools/transition_pipeline_v2
```

The complete `python -m pytest -q` suite also collects the portable extension
regressions. The fixtures are synthetic or in-memory; they do not depend on a
private music archive. They verify correctness contracts, not human musical
preference. See [validation summary](VALIDATION.md) for historical aggregate
real-data comparisons and their limits.
