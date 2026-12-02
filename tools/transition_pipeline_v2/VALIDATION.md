# Historical V3 validation — aggregate results

The following measurements were recorded on 1 December 2026 before this
source-only handoff. The raw recordings, paths, artist names, fingerprints and
individual historical journals remain private. Counts in different sections
overlap and must not be added as independent audio mixes.

## Geometry (independent recorded metadata)

| | Original | V3 |
| --- | ---: | ---: |
| Candidates compared (156 pairs, 183 tested unique sources) | 8,325 | 8,325 |
| Total original numeric refusals | 6,367 | — |
| Exact early refusals retained by V3 | — | 5,058 |
| Original numeric permits retained | 1,958 | 1,958 |
| Lost original permits in this sample | — | 0 |
| Full numeric processing, including original fallback | 152.609 s | 74.222 s |
| Requery the completed matrix using different mix-only parameters | — | 2.352 s |
| Requery following independent saved-index opening | — | 2.462 s |
| p95 first check, excluding V3 fallback | 68.943 ms | 6.263 ms |

Of the original numeric refusals, 79.44% were rejected early. The full numeric
route was 2.056× faster on this independent sample. The earlier disjoint
38-track sample compared a further 2,997 candidates with 637 original permits
and no lost permit. A numeric permit is not an acoustic mix acceptance.

## Source measurements (actual audio)

196 distinct original recordings were decoded in bounded RAM. 1,568 requests
were compared against the same original detector. Physical front-measurement
calls fell from 186,592 to 50,568 with 136,024 exact reuses. The measured
detector/gate time excluding initial decode fell from 32.258 s to 11.855 s
(2.72×). The complete numeric evidence and decisions matched. This particular
isolated-peak branch rejected all 1,568 variants in both implementations; that
does not prove the tracks cannot be mixed. It measures the equivalence and
cost of this gate only.

## Limitations

- No result here demonstrates a new two-hour set completed in one specific
  time. The attempted new Chill Rave build was blocked by the configured
  resource admission before source analysis. It did not furnish a new
  end-to-end playback/build-time ratio.
- The measured comparisons neither prove a population-wide 99% prediction
  accuracy nor authorize hard rejects based on approximate attack prediction.
- Full-set joint chapter search and bit-equivalent incremental physical DSP
  were not completed. The prefix checks are necessary-condition checks, not
  a substitute for rendering and measuring the original quality gates.
