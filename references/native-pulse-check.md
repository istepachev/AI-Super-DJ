# Native timing review before a transition

Run from the checkout with the configured project interpreter. Use authorized
local stereo recordings and the existing workstation policy. Supply a new
report path inside the configured work directory.

```
python -B -m tools.review_source_pulses request.json result.json
```

This command reads the source and writes measurements. It does not render,
modify music, download models or approve a transition. Keep the original file
digests, input clock, test parameters and report with the build receipt.

## Request

Supply one object with these fields.

| Field | Input |
| --- | --- |
| `source`, `source_sha256` | Path to readable stereo audio and its lowercase SHA-256 file digest |
| `rate` | Source sample rate as an integer, 16000–192000 |
| `role` | `tail` for the outgoing deck, `head` for the incoming deck |
| `beats_per_bar` | 3 or 4 quarter notes |
| `quarter_frames` | Strictly increasing absolute integer sample positions including the exclusive end |
| `target_quarter_frames` | Optional intended deck positions with the same number of boundaries |
| `drums`, `drums_sha256` | Optional path and digest for a separate, full-length synchronized stereo estimate |
| `phase_probe` | Set to true to repeat the search on shifted grids |
| `instrumental_views` | With local separation, also check bass and other accompaniment |
| `relative_review` | Check stereo recurrences in weak cells as a separate review |
| `sharp_review` | Compare short signed stereo fronts in different bars, with two shifted searches |
| `source_fronts` | Additional original stereo onset diagnostics, on by default |

For two decks use an object containing `outgoing`, `incoming` and
`target_quarter_frames`. Each deck has its own source object and its own meter.
Specify the target clock once at the top level. Both recordings must have
distinct digests, the same sample rate and the same number of quarter
intervals. Each source review covers up to 256 quarters and 240 seconds.

If the clock is in doubt, keep the supplied quarter positions. Provide
`model` with beat and downbeat times in seconds, set
`compare_bar_clock` to true and inspect the separate bar comparison. To use
a model clock directly, omit `quarter_frames`, supply `model.beats`,
`model.downbeats`, `model.bpm`, `first_bar_index` (zero based) and
`bar_count`. Review the selected bars against the audio. Alternate windows
cannot contribute evidence to the original cue.

## Screening before separation

Set `coverage_only` to true at the root of a single or paired request.
Supply the same clocks, rates and source digests as for a full review.
Omit optional analysis flags, extra layers and section search. This fast
path reads only the stereo excerpt and does not invoke a separator. It
ranks local checks on the two native timelines independently. Keep the
actual output and sum checks on the shared clock.

The separate `accents` section compares energy growth in five stereo bands
from bass to treble, once per subdivision. Each zone uses the same search
width as four nearby controls halfway between subdivisions. At least
three controls and real margins are required. `stronger` indicates a
contrast over one unit above the median control on the capped growth
scale. A null means there is insufficient context. Positions in a bar are
relative to the first supplied quarter. Intervals above two seconds leave
this section empty. A recurring accent can explain the pulse through a
break, but does not certify a drum, shift a guide or change the priority.

The preview compares recurring attacks in 100–1400, 35–180 and
1500–3500 Hz bands. Index zero is the first overlap boundary. A gap of
eight active beats reaches the existing limit. A repeated bass line that
disappears for at least half the interval also deserves a check. `first`
marks weak coverage in both body and upper bands. `check` recommends
inspecting a gap or one weak band. `unrated` means fewer than 16 beats or
fewer than eight active interior beats. `normal` has no such warnings.
None of these labels certifies timing. The mono search can lose opposite
stereo transients, and silence, later gain routing and template recovery
can change the final coverage. Never use these hints to exclude a track.

## Searching for a fully measured excerpt

In a two-deck request add `section_search` with `first_downbeats` and an
optional boolean `all_subdivisions`. The two zero-based downbeat offsets
come from the source phrase labels. Use 0 for each cut that starts on a
downbeat. Each offset must be smaller than the common meter. Supply a
target of one or more complete bars and the actual source clocks, which
may contain more bars and differ in length. Use local separation on both
sides and keep phase checks enabled.

An eligible bar-aligned section has a reproducible measurement on every
quarter, or every sixteenth with `all_subdivisions`. Interior spacing must
allow the selected landmarks to coexist. The report retains the rejected
sections with missing slots, locked positions and spacing conflicts.
`first_quarters` is null if either source fails. Otherwise the two selected
indices are relative to the original source cuts. No automatic shortening
or replacement of a requested transition occurs. Verify the trim
boundaries, downbeat, phrasing, audibility, stretch and blend separately.

## Reading the result

- Slot 0 is the first quarter. Slots 1, 2 and 3 are its next three
  sixteenth positions. Each bar has 12 or 16 slots. Round from absolute
  boundaries. There is no attack assigned to the exclusive end.
- File-based drum estimates supply one context. For repeated measurements
  omit the estimate and use the configured local separator on 48000 Hz
  stereo. Five cuts require distinct real starts with enough pre-roll.
  A short intro can leave only one measurement. Retain the gap.
- Read `points` for absolute samples. In `contexts` add the crop start to
  each local frame. Treat all crops as observations of one recording.
  Count confirmed drum positions separately from accompaniment, additional
  attacks, clipped fronts and positions with no verified onset.
- Check `repeatability` on each subdivision and in each third of the
  interval. On five cuts the narrow check needs four corroborating times.
  The original estimate, that cluster and both shifted-grid measurements
  must fit in one 250 µs span. Report exact sample matches separately.
  At 48000 Hz one sample lasts about 20.83 µs. A stable time can still
  identify the wrong sound. Use independently timed material for accuracy.
- For a pair, `forecast.corroborated` projects the observed bounds through
  the proposed quarter map. Differences use incoming minus outgoing. An
  interval entirely outside a limit flags a timing risk. An interval crossing
  it needs inspection. Missing evidence stays unverified. These bounds cover
  linear interpolation only. They predict neither a particular stretch engine
  nor the audible sum.
- Before a review render inspect `spacing`. When extending a sustained
  centre, check the actual stereo joins with `preflight_sustains`. Render
  from the unmodified stereo sources. Protect the attacks on both sides.
  Reject conflicting intervals without truncating, padding or moving a cue.

## Interpreting repeated audio

A recurring sound can be localized in the source while its instrument
remains ambiguous. `relative_timing` uses directly supported references at
the same position within a beat. The whole fragment and its early and late
parts must agree. Keep the offsets from each peer. Distinct estimates remain
competing, even if one of them lies exactly on a grid mark.

For a separate listening comparison, call
`superdj.review_recurrence.comparison_plan` with the original absolute
guides, selected source frames, local playback targets and trim boundaries.
It can propose an extra position in a gap only when the reference is still
preserved at its measured frame. Its output cannot contribute drum votes.
Reopen both tracks, search the stereo waveforms without the time-warp map
and verify all previous anchors as well as each proposed repeat. Compare
the two-deck sum and the editable curves. Preserve the earlier project.

## Two instruments in one cell

`repeated_candidates` reports physically observed alternatives that recur
on distinct source crops and both shifted search clocks. The same sound
may be listed first in one crop and second in another. Every crop has
at most one vote per sound. Two nearby candidates in a single crop make
a match ambiguous. The full span across the accepted observations must
fit in 250 µs. A missing phase record leaves candidate status unknown.
The report gives primary and competing timestamps separately. These
extra observations do not change the primary metric or qualify a section.

Use `inspection_cues` for the first point to audition. A second onset
requires its own evidence on both signals, agreement across distinct
crops and stability under both shifted searches. Ambiguous choices,
locked events and manual cues cannot be displaced. These suggestions
do not modify either deck. Count the accuracy of the first choice
separately from finding a matching time among several alternatives.

## Recurring transients

`sharp_timing` compares signed stereo slopes with several other bars. It
can identify a competing attack in a cell. It cannot certify percussion
or create a missing beat. The full detector may refine an existing
recurrent drum by up to 500 µs when its two upper bands agree and both
the short and long stereo comparisons with the drum estimate place the
same edge within 50 µs. The event keeps the earlier observation and its
timestamp. Independent checks of all five contexts and clock shifts
still determine eligibility. The 250 µs test remains unchanged.

## Avoiding late refusals

Review the source coverage and local timing before stretching. The bundled
priority order only selects the first places to inspect. Check every
required position, including those outside the first group. Apply a hard
rejection early only if the material already measured makes a required
final condition impossible and the active recovery path cannot change it.

Check the two prepared decks on their shared clock, then local coverage
on the audible route. Run the independent sum and complete export tests
afterwards. A saved project or zero residual on a chosen set of anchors
does not establish complete detection, audibility or application playback.

### When a front disappears in the blend

On a coverage refusal, inspect `evidence` on the exception. Locate
`missing_required_frames` and `missing_observable_frames` relative to the
start of the overlap, at the reported sample rate. The former lists
unverified mandatory cues. The latter lists unmatched positions that
were identifiable in the separate deck. Keep the ambiguous source
positions separate. None of these lists identifies a defective source.

An unchanged overlap needs only one fresh drum estimate across its
frequency bands. A residual correction changes the samples and requires
a new estimate if the next pass needs one. A complete, strong delay
measurement that cannot be replaced or corrected can already rule out
the current attempt. The usual verifier reports that refusal with the
same clock, thresholds and recovery order.

### Source competition before stretching

A pair request with `coverage_only` includes `competition.tail` and
`competition.head`. A quarter at index 1 is the first position after
the start boundary. The end boundary is excluded. No audio is stored in
the response. These numbers do not estimate the timing of the master.

Each side supplies a 100–1400 Hz patch at each observed front. When the
competing side has no measured front, sample its audio at the proposed
guide only as interference. Form the normalized correlation at the
isolated level and with the competitor at half and equal RMS. Require a
distinct peak away from the search boundaries. List the missing and
shifted matches separately. A shift of exactly 3 ms is still on time.
This 8 kHz test cannot confer microsecond clearance.

The `competition.paired_bass` check compares both 35–180 Hz patches at
the same anchor and equal normalized level. Each must have an eligible
front and a unique peak with correlation at least 0.90 in isolation and
on that same sum. `split` lists the beats where each offset is within
±3 ms yet the pair differs by more than 3 ms. Positive `head_minus_tail_us`
means that the incoming match is later. Check these beats and their
neighbors with the actual stretch, gain and filters. A missing match or
an empty list does not certify alignment. Delays are in steps of 125 µs.

With at least eight distinct isolated observations, `review_masking`
flags an excerpt retaining at most half the observations at half level
and at most a quarter at equal level. Inspect the indicated side and
beats with the intended gain automation. The `lag` signal records
repeated delayed matches for diagnosis only. A `small` sample is
unrated. No signal blocks a transition, substitutes an onset, changes
the existing coverage order or bypasses a final verification.

### Cross-check before reusing a different cue range

Send `{"compare_windows": [first, second]}` with the actual JSON objects
from two or more single-source reviews. Use different quarter ranges of
one recording, the same sample rate and meter, five separation contexts
and phase probes. This comparison rereads measurements in memory and
does not run separation again.

Only equal absolute guide samples on the same subdivision are compared.
Adjacent guides are never merged. Each matching position has one list
of original window and slot indices (zero-based). `primary` uses only
the original corroborated hit. `including_other` also considers measured
secondary fronts. Both use a single combined interval of at most 250 µs.
A chain of pairwise agreements is insufficient. A unique match has a
recorded time in every window. Ambiguity, protected edits, missing
measurements and lack of overlap remain visible. Inspect disagreement
before committing to a stretch. Repeated analysis of a file supplies
no additional independent ground truth and cannot approve a transition.


For a second look at disagreements add `"recheck_source": "recording.wav"`
beside `compare_windows`. Use the original native stereo recording. The
file identity, sample rate and decoded sample hashes of every context
are checked. With the original guide held as reference, five local
searches centre the search region at 0, ±0.5 and ±17 ms. These are
perturbations of the search, not five independent attacks or votes.

The recheck records all five positions. An `inspect` reference requires
the entire raw span and at least one measured candidate within 250 µs
combined, a reading within 3 ms in every window and no competing close
matches. It is an audition cue only. The original measurements, alternate
candidates, disagreement and missing counts remain unchanged. Two nearby
sounds may be separate instruments. A protected or ambiguous selection
is never resolved this way.


When a spectral time follows an existing high-frequency strike by
0.5–4 ms, the detector can revisit the earlier observation. It requires
two high-frequency bands, at least three other bars, a sharp stereo
edge within 0.5 ms of the early observation, a full 250 µs support
interval, matching short and long drum waveforms, and rejection of four
deliberately shifted drum layers. The first transient is reported as
`recurring_slope`. The spectral frame and previous evidence stay in the
same event. This is one stroke, never a new hit in an empty subdivision.
Manual edits, other candidate onsets and close pairs remain protected.


### Checking intervals through a quiet passage

Use `"rhythmic_intervals": true` together with `"coverage_only": true`.
For a pair, request intervals on either or both sides separately. Supply
the meter and native quarter boundaries including the final endpoint.
Quarter durations from 0.24 to two seconds are supported.

The optional report compares the stereo mix at like subdivisions. Each
`link` measures delay in the centre and again in two separate flanks.
A positive delay means the second excerpt is later relative to its guide.
A `repeated` position belongs to a loop in three distinct bars. All three
pair delays around that loop must sum to zero within 250 µs, including
the worst combination of flanks. A `conflict` overrides a consistent loop.
`paired` means only interval evidence is available. The analysis uses
neighbourhoods up to 82 ms on either side. They can overlap at adjacent
subdivisions and cannot establish how many attacks occurred.

Inspect `within_250us` on each link separately. A measured drift can be
consistent around the loop and several milliseconds away from the grid.
This report never supplies an absolute event, tempo change, percussion
vote or playback anchor. It has no effect on a transition verdict.

### Forecasting a loss of bass

For a pair in coverage-only mode, add `"bass_preview": {}` at the pair
level. Supply the actual target quarter boundaries. The default assumes
the standard handoff and unity levels. Options are `"style"` (`"default"`
or `"zhilin"`), `"level_db"` (outgoing and incoming gains in dB), and
`"handoff"` (start and end of the bass transfer in shared beats).
Use the selected route. Do not apply this approximation to a loop,
an echo bridge, a deck with its own percussion routing or a vocal edit.

The preview maps 35–180 Hz stereo power through the planned quarter
intervals. Each complete half-second block contains 25 shorter estimates.
`spans` lists predicted losses deeper than 18 dB in the active portion
of the existing check. `optimistic_spans` sums amplitudes with coincident
phase inside each short interval. Times are seconds relative to the
first target frame. Four consecutive affected blocks set `check`.
Inspect the source boundaries and transfer window before stretching.
Neither curve can predict phase cancellation, the exact filter leakage,
the mastering level, or how the stretched waveform will sound. Verify
the final audio with all regular checks.

For a pair in a common meter, add `"compare_handoffs": true` inside
`bass_preview` to test the incoming deck at the scheduled gain and
3 dB below and above it. A warning at only some gains is marked
`sensitive`. If any trial warns, compare shifts of one to eight bars
on either side, retaining the width and keeping the midpoint in the
middle half. The nearest suggestion must clear all three warnings
without increasing the longest gap or total affected time in any
trial. It uses the engine's custom smooth bass curve, which may have
a different shape from the default reference curve. Treat this as a
listening cue only. No audio, source timing or plan is changed.

### Repeats in the stereo difference

Include `"stereo_intervals": true` on a source with both `coverage_only` and
`rhythmic_intervals` enabled. The ordinary sum-channel report is unchanged.
The `difference` object records a separate run on (L − R)/2. Each run must
close its own three-bar loops. The `agreement` object excludes loops touching
a disputed position, including any shared link whose six delay measurements
span more than 250 microseconds. A difference-only match may locate a repeat
when the two channels cancel. It gives no absolute attack time.

### A second check for a masked deck

For a rendered stereo overlap, call `superdj.pulse_contribution.challenge_position`
with the sum, a pair of aligned stereo decks, the query frame and sample rate.
Use float arrays on the same timeline. The test fits and subtracts a competing
waveform with a freely estimated delay, then measures forward and reverse
matches over two durations. Four nonzero translations of each input, plus
five negative controls, must pass before a side appears in `supported`.
Read the measured delays even for a supported side. A delayed signal can
pass these controls. A position near a file edge may lack sufficient context.
This test cannot certify a percussion attack, the audibility of an individual
instrument or the quality of the mix.

### Retaining measured positions between quarters

An optional source `subdivision_frames` array supplies the original integer
grid, starting at the first quarter and **excluding** the final boundary.
Use four entries per quarter. Positions 0, 4, 8 and so on must agree exactly
with `quarter_frames`. Each interior label must be closer to its intended
subdivision than either neighbour. A partial or relabelled clock is rejected.
For interval previews include `rhythmic_intervals`. Coverage and energy
previews still use quarter boundaries.

A full review can also take `target_subdivision_frames` next to
`target_quarter_frames`. Specify these once at the top level for a pair.
Source labels can refine search windows. They never substitute for a
measured onset. Forecasts still use the actual measured sample and a
linear map between adjacent quarter boundaries, compared to the shared
target. When no recorded subdivisions are supplied, the original
round-to-even clock is retained.

### Checking the stereo waveform at a suspected mask

`superdj.pulse_curvature.curvature_position` takes the same arguments as
`challenge_position`. It searches the second difference of the two channels
in both directions over four window sizes. It also checks the centre of
the sound, rejects a muted centre and tries moving each excerpt while
holding the other fixed. The controls are counted separately for each side.
Both methods are optional inspections of the rendered stereo waveform.
Never use either to fill a missing drum, move a cue or waive a final test.

For a close rival, `multiscale_position` keeps separate first, second and
third difference measurements. At least one order must pass every control.
The other orders must independently support the centre and the same peak
in two symmetric windows. A disagreement larger than two samples rules
out a shared match. The per-order attempts retain rejected evidence.
This is a waveform readback check and does not change onset detection.

### Timing a recurring rise before separation

Set `repeated_changes` to true on a source request to inspect attacks in the
original stereo recording. This is available both in `coverage_only` mode
and in a full review. The option is per deck. The returned samples use the
source clock, even when the file is cropped for analysis. Provide surrounding
bars when possible. A very short excerpt may not include enough occurrences.

The check searches the sum and the difference of the channels independently
on every subdivision. It compares three window sizes around each local rise.
Signed waveforms must match over three durations in at least three other
bars. Neither the average nor the median reference uses the current bar.
The complete range of local, transferred and reference times must fit within
250 microseconds. Each entry in `fronts` keeps its own timing bounds and evidence indices.
When multiple time ranges cannot be combined, the cell retains every
candidate without selecting a single time. This includes possible echoes.
Do not treat the number of candidates as the number of instruments.
The search extends to 45% of the adjacent subdivision, capped at 100 ms.
Each reference must be compatible with the complete three-window onset
range on the subject. Outlying proposals are logged in `disputed_peers`.
Every retained peer, both references and the original must still agree.
A missing entry means that the rise was not established. These additional
landmarks do not assert that a drum played, authorize a warp, or contribute
to the existing acceptance counts.

### Transients close to a midpoint

Set `inspect_borders: true` together with `repeated_changes: true` on a
source. This optional second pass extends the subject search up to 60%
of a subdivision, capped at 135 ms. The reference bars keep their original
limits. The separate `borders` list contains an absolute time, the slot
whose reference matched, and the two neighbouring slots. The nearer slot
is left unset if any part of the measured interval touches the midpoint.
This list can overlap ordinary observations from an adjacent phase.
It never changes cells, selects a winner or adds a beat to coverage.

### Sharp edges over bass

Set `bass_taps: true` on a stereo source, with or without `coverage_only`.
For each subdivision the detector excludes the examined bar before gathering
repeated sharp edges. It uses one example per reference bar, a minimum of
three other bars, and requires correlated low bass and midrange. Two
disjoint groups of references check the pooled time when at least six
are available. A signed five-window comparison locates the candidate.
The detector independently checks two lower-band lags and the timing
of the tap above 2.1 kHz. A weak remnant alone must also pass the
short and long gain tests against the reference bass. The full range
of the actual timing trials must fit within 250 microseconds.
`high_lags` also records two auxiliary filter responses for inspection.
Its first entry and the two independent 40 ms searches in
`wide_lags` contribute to the interval. A displaced tap can otherwise
leave a convincing local projection around the bass peak.
All positions are original sample indices. Offsets and lags are samples.
This is the sharp edge associated with bass, which can differ from the
beginning of a low note. No drum claim, clock correction or increase
in coverage follows from this observation alone.

The same option reports `bass_phase` separately. Three lower-band
templates (32–230, 110–720, 40–550 Hz) must agree with the combined
estimate within 250 microseconds. The result is a relative time of a
recurrent bass waveform. A high attack is not required. Never count the
two times as two hits or substitute one for the other. The full range
of each measurement must lie inside the cell between adjacent midpoints.
For the outermost cells, use the spacing of the nearest guide on the
other side. Crossings and ties are reported under `unassigned`.

## Soft percussion and reference bars

For a gradual attack the recording may have no single physical start sample.
A source request can include `texture_reference` with its own `quarter_frames`
array (the first quarter of each bar is at index zero modulo the meter, no
terminal boundary). The array describes other bars of this same recording.
This optional analysis reads one complete stereo recording. Additional
`exclude` entries are pairs of sample indices with the end excluded.
The complete test interval and all waveform margins are always excluded
from reference selection. The `component` used for learning can be
`side` (default), `mid`, `left` or `right`. The positive integer
`step` selects seed bars at that spacing (default 5).
Use this in a coverage preview or a full source review.

The reference is the first half-amplitude crossing on the rise to the
peak of the smoothed RMS envelope. At least eight other bars contribute.
Two disjoint groups of bars, the overall mean and the median waveform
must agree within 250 microseconds. The source time is then measured
by searching for the signed waveform at multiple scales on at least two
stereo projections. These projections can share a channel. Do not count
them as independent performances. An energy and shape check at the centre
guards against a missing middle between two matching shoulders. A crossing
is a relative phase reference, not a kick classification. Several patterns
may occupy a single slot. Inspect their distinct times individually.
No timing change, quality gate or detection count uses these suggestions.

The separate `pulse_layer_match.match_layer` helper checks correspondence
at given source samples on two synchronous stereo arrays. It requires a
unique signed match in both directions, a non-silent centre, and the same
lags after moving the layer by ±0.5 and ±17 ms. Default slope and optional
low-frequency phase comparisons are separate. A match does not certify
that a particular instrument started at that sample.

### Keep two sounds together

Request `texture_reference` and `bass_taps: true` together for
`companion_offsets`. For each recurring pattern the comparison reserves the
complete test bar. Other observations at the same subdivision in at least
four different bars must agree on a signed separation between 3 and 50 ms.
The full uncertainty must fit in 250 microseconds. The nearest witness must
be no more than two bars away. A conflicting pair is left unresolved.

An `observed_pair` has two source samples. Use the actual spacing of that
pair to preserve both sounds. A `secondary_only` record has just one
observed event and a relative projection from other bars. Its
`primary_frame` remains null. Keep this distinction in review exports.
Never use a relative projection as a detected low-frequency strike.

The review transport accepts an explicit `rigid_intervals` list of
zero-based edge indices between interior landmarks. Both sample positions
must move by exactly the same integer amount. This copies all stereo samples
between them, leaving both outer guards and the ordinary interval checks
in effect. An edge adjacent to a trim, a reversed interval, or any change
in separation is rejected. Run `landmark_conflicts`, then
`preflight_sustains`, `render_landmarks` and `verify_landmarks` with both
measured positions. Reopen the output and verify the actual waveforms.

The `drift` field inside a texture report separates constant delay from
changing spacing. It compares each pattern at the same subdivision across
at least six bars. Each entire bar is held out once, including all of its
subdivisions. The robust fit never substitutes for a missing event.
`drift` requires both predicted changes to exceed 500 µs with the same
sign and every held-out time interval to lie within 250 µs of the forecast.
`recheck_spacing` warns when a larger discrepancy exceeds 3 ms even after
subtracting the largest observed forecast error at both ends. Individual
phase estimates in that group failed the timing check. These diagnostics
concern only the observed portion of the passage. Recheck the tempo and
verify the audio again before using any proposed alignment.

### Independent check of tempo against the recording

Set `"repeated_spacing": true` on a source, including in a coverage
preview. No templates, isolated layers or chosen onsets are required.
`first` and `second` in the resulting links are zero-based quarter
indices. A positive lag means the second sound is later relative to its
guide. Add it to `guide_gap` to obtain the observed interval in samples.
For gaps of one, two, four or eight bars, the search uses two widths and
both directions on the signed stereo differences. The return template
uses the matched fragment, then searches freely on the other side.
Every accepted link has four lags spanning at most 250 µs.

The tempo check uses only disjoint sets of even and odd bars, with one
vote per pair of bars. Each set predicts the other. The summary gives
two estimates of samples per quarter and the worst held-out error.
`few_bars` and `inconsistent` do not justify a constant correction.
A repeat can belong to a pitched instrument or a recurring vocal. Even
a repeat with a measurable period does not locate the first beat,
establish the meter, fill in a missing attack or change the grid.

### Individual rises without a repeating pattern

Set `"local_rises": true` on a source to inspect each subdivision
independently. The search uses the increase in the energy of stereo
differences over three analysis windows. Total energy must agree with
both left and right or with both mid and side. These are views of one
recording, including when a sound is panned to one channel.

Each contact is retested with the audio moved by one sample, half a
millisecond and 17 ms each way, with additional room near cell boundaries.
After undoing the known translations the full range must fit in 250 µs.
A reversal, muting the centre, replacing it with nearby audio and moving
only the centre challenge a spurious fixed-time match.

For a closer look set `"verify_rises": true` together with `"local_rises": true`.
This retains the baseline tests and adds 20 probes. It checks more shifts,
inverted polarity, channel exchange and gain, as well as manipulation of
the central 4 ms on each side and replacement from 240.35 ms away.
Each surviving positive estimate is remeasured in a ±9 ms search centred
on the detected contact. The new estimate must converge to the same sample
after reversing the shift. All supporting timing bounds, including the
original search, must fit in 250 µs. A missing donor or an ambiguous
substitution with another real attack keeps this contact out of the
verified count. This checks stability, without assigning an instrument.

Only one uncontested contact with complete checks can yield a frame.
`skipped` identifies inadequate source margins. Multiple contacts stay
visible with their own bounds even when just one passes. Times are in
absolute source samples. An isolated change in a guitar, consonant or
synthesizer can pass these checks. This report never establishes an
instrument, assigns a drum to an empty beat or changes a mix decision.

### Check phase before attempting a stretch

Provide the full source with `texture_reference`, `repeated_spacing: true`
and `review_phase: true`. The two texture views are mid and side by
default, or left and right when either channel is requested. Both are
derived from the same recording.

A trial clock requires a consistent direction of drift in both the
repeated sound and the waveform intervals. Validation withholds complete
bars and every comparison touching those bars, then checks the full
uncertainty interval, including rounding to the sample grid. At least
six observed bars are required. No trial extends before the first or
beyond the last observation of that pattern. `guide_frames` are possible
grid positions, starting at `first_slot`. They never count as onsets.
`conflicting_slots` lists any indices where the suggested phases of two
patterns differ by more than 250 µs. Distinct instruments can be in time
at the same tempo but start at different phases. Inspect each sound
before choosing which to align. The check never modifies the supplied
clock or overrides a failed verification.


### Verify a recurring sound before using its timing

Set `verify` to `true` inside `texture_reference` to request the slower
check. Reference learning excludes the entire observation and a 325 ms
margin on either end. The search compares the waveform with its
time reversal, requires the decay to support the initial estimate and
checks the 9–20 ms interval for evidence of a conflicting shift.

The model remains fixed during the second search. Each trial re-detects
the sound in a 200 ms excerpt centred on the observed point. The excerpt
stays fixed while the signal moves. This tests that specific sound
independently of the original guide. The initial wider search must still
have detected the sound and assigned it to a unique subdivision.

Each `cells` row has a `validation` record. It requires exact recovery of
all translations including a single sample, rejection after muting,
replacement, reversing or shifting just the centre, and a combined
interval no wider than 250 µs after undoing the shifts. For every
record the times in `probes` are relative to the original sound, in
samples. The bounds on the record itself are absolute source frames.
The test is conservative. If a replacement contains the same timbre
as the original, a positive match still prevents verification.

Inspect `withheld` for inconclusive and edge cases, and `unassigned`
for measurements near another slot. A different recurring sound can
coexist at the same position. Verification tests the selected model
only and never classifies a texture as a kick. Without `verify`, the
original short-window search remains available.

### Full-sample stereo search

Use `"sample_search": {"slots": [0, 1, 2, 3], "verify": true}` for
a disputed quarter. Each slot is a zero-based sixteenth from the
beginning of this excerpt. Omitting `slots` examines the whole clock.
Both full and source-only reviews support this diagnostic. Verification
is on by default and may be slow. With `verify: false`, the result lists
hypotheses and never reports them as verified.

The detector scores every sample. Peaks in the original stereo level,
slope and bass signals share a 12 ms neighbourhood. A separate transient
search covers peaks with little change in the average level. It can keep
more than one event in a cell. It cannot resolve every overlapping sound
or assign an instrument. It preserves the original classification, grid
and playback. The usual one-result search is unchanged unless a caller
requests `source_fronts(..., every_sample=True)`.

Verification searches a wider window after each intervention. It requires
the same method and one match on positive trials, no match near the old
time after damage or substitution, and a combined range within 250 µs.
A silent, missing or ambiguous observation cannot certify an attack. At
48 kHz, the test includes 50 trials per event with translations of one
sample and other offsets outside the coarse search step. `near` lists
the signed residual in samples and the method. `bounds` and `frame` are
absolute sample positions. Only events that also fit between the two
neighbouring midpoints contribute to `verified`. A slot with several
verified sounds is marked `competing`. No event is selected for playback.

## Regression evidence

See [the frozen comparisons and known failures](pulse-checkpoint-20261228.md) and [the replay commands](pulse-reproduction.md). The portable cases separate detection from candidate ranking and from repeatability on overlapping windows. A successful replay of a historical choice is not a certification of the original transition.
