# Verifying percussion between beats

These opt-in analysis and rendering functions require the original stereo
mix and a sample-aligned local drum estimate. Begin with a confirmed track
clock. The detector does not estimate tempo.

## Reproducible pass

1. Preserve native phase, source hash, sample rate, input range, beat times
   and intended overlap. Subdivide each beat interval into four equal parts.
   Round absolute positions independently and omit the final end boundary.
   Use the same slot order for both decks and one output clock.
2. Run `superdj.review_events.analyze_percussion(source, drums, ticks, rate,
   drum_start=offset)` on the untrimmed source. `offset` is the frame at which
   the isolated excerpt starts. Use stereo frame arrays. Optional additional
   separation contexts are `(offset, drums)` pairs from the same material.
3. Save guides, signed offsets, event methods and evidence for each slot.
   `event=None` means no drum attack was confirmed. Retain the distinction
   between a separate stereo accent, an attack before a cut and an empty
   slot. Never count interpolated clock positions as detected hits.
4. Use `superdj.review_stretch.render_landmarks` on stereo audio with ordered
   pairs of local source and output frames, including both endpoints. Keep
   the original audio, with no isolated layer mixed back in. Reject unsuitable
   spacing or excessive stretching and select a compatible window.
5. For a second pass, separate the rendered deck independently and analyze it
   on the output clock. Call `review_repeat_alignment.refine_repeated_attacks`
   with source, drums, original events, output observations, rate and
   `drum_start`. Re-render from the original if the timing changes. Use
   `review_bar_repeats.refine_bar_repeats` for repeated positions in a bar.
   Verify each accepted shift with `verify_repeated_attacks` and
   `verify_bar_repeats` on the before and after waveforms. Keep the results
   of both checks after the final render. Revert any unsupported shift.
6. Reopen the export. Check decoded landmarks with `verify_landmarks` and
   `review_verify.search_attack`. Report confirmed hits divided by scheduled
   slots separately from the transfer accuracy of confirmed landmarks.
   A source-assisted match and an independent detection measure different
   things. An absent hit on either deck prevents a confirmed pair.
7. For two-deck review, use an authorized DJ.Studio template. Preserve each
   lane's clock, cue points, editable automation and original source identity.
   Check both embedded audio members and the actual summed transition.
   Archive validation alone does not establish application import or playback.

## Regression tests

Run `python -m pytest -q tests/test_review_*.py tests/test_djstudio_review.py
tests/test_percussion_grid.py tests/test_source_deck_fronts.py` with shell
glob expansion. The test inputs are local numerical fixtures. No project,
recording, model checkpoint, private path or credential is required.
