# BEGOVIC ORBIT

Continuous-time verification of a neural-network controller on the ARCH-COMP spacecraft docking benchmark.

![Conditional coverage through 12 of 40 seconds and final SAFE leaf counts for each completed layer](figures/coverage.svg)

**The local checker covered the full initial set over 0–12 seconds** under the fixed model and numerical assumptions. This covers **30% of the 40-second time horizon**. The remaining 28 seconds are unresolved. Independent numerical proof review is still pending.

## Layer 12 results

| Metric | Local result · 26 December 2026 |
| :--- | ---: |
| Decision | `SAFE_12S_CONDITIONAL` |
| Exact fraction of initial volume covered through 12 s | 1/1 |
| Final SAFE leaves | 31,829 |
| Unresolved leaves at 12 s | 0 |
| Final leaves × 20 closed time slabs | 636,580 |
| Evaluations | 34,515 |
| Adaptive splits | 2,686 |
| Zero-Replay root evaluations | 29,143 |
| Full recurrent replay evaluations | 5,372 |
| Verified checkpoint files at 12 s | 540 |
| Indexed binary64 endpoints | 6,875,064 |
| Structural and strict transition checks | PASS |
| Deliberately invalid inputs rejected | 14/14 |

## Layer 13 pilot

The pilot compared 64 leaves in eight ancestry groups. Reusing the cached state and reconstructing it from the initial region produced bit-identical states, masks, score vectors and 1,280 diagnostic margins. All 59 SAFE endpoints matched. Five leaves remained UNKNOWN. A separate replay of 16 children from eight parents, including all five unresolved parents, returned 16 SAFE results. The pilot does not establish full coverage through 13 seconds.

| Path for the same 64 leaves | Wall time | Speed relative to replay |
| :--- | ---: | ---: |
| Full recurrent replay | 4.398 s | 1.00× |
| Zero-Replay with decoded states ready | 0.381 s | 11.54× |
| Zero-Replay including the full 12 s cache load | 6.322 s | 0.70× |

For this batch, loading all 31,829 states took 5.941 s and made reuse slower overall. These single-run timings used 16 workers. The load includes reading, hashing, parsing and decoding the 12 s cache. Earlier layers and preflight checks are excluded. The OS cache was not flushed.

## Approach

- Continuous-time plant enclosure: 20 closed 50 ms slabs per one-second sample-and-hold step, Taylor remainder bounds and outward rounding.
- Controller bounds: interval propagation, affine tanh enclosures and backward linear relaxations.
- Recurrent state transfer: 24 generator slots. Fold old uncertainty into residuals before recycling four slots with 4 + 4 * (k % 5).
- Zero-Replay: canonical hexadecimal binary64 checkpoints bound to model and parent hashes. Newly split children replay from their own geometry.
- Exact rational bisection guided by enclosure-derived heuristic scores.
- Separate structural auditor: Python Fraction, struct and hashlib. Rust BigRational for exact rational quantities.

## Completed layers

| Prefix | SAFE leaves | Leaves × slabs | Exact closure |
| :--- | ---: | ---: | :--- |
| 0-1 s | 163 | 3,260 | 1/1 |
| 0-2 s | 870 | 17,400 | 1/1 |
| 0-3 s | 2,222 | 44,440 | 1/1 |
| 0-4 s | 3,305 | 66,100 | 1/1 |
| 0-5 s | 4,173 | 83,460 | 1/1 |
| 0-6 s | 8,123 | 162,460 | 1/1 |
| 0-7 s | 13,211 | 264,220 | 1/1 |
| 0-8 s | 18,024 | 360,480 | 1/1 |
| 0-9 s | 22,832 | 456,640 | 1/1 |
| 0-10 s | 26,646 | 532,920 | 1/1 |
| 0-11 s | 29,143 | 582,860 | 1/1 |
| 0-12 s | 31,829 | 636,580 | 1/1 |

Each row multiplies the final leaf count for that layer by 20 closed time slabs. UNKNOWN means the bound was inconclusive.

## Source and evidence

The [Rust source](src/main.rs), [numerical kernel](src/numeric.rs), [structural auditor](structural-audit.py), [recorded audit](evidence/structural-audit.json) and [reproduction notes](REPRODUCE.md) in this repository belong to the earlier **Layer 9 snapshot**. The updated figures above summarize later local work. The upstream model, raw checkpoints and later runs are absent from this snapshot. A clean checkout cannot reproduce the 12-second result.

Local SHA-256 identifiers for future comparison

| Artifact | Digest |
| :--- | :--- |
| Layer 12 checkpoint | `294bc31c12ff9dad94ab55c660edfffbfb242e29cf4f6b17768b0e93804686c6` |
| Final 12 s state index | `7d93614c562b7ce17be8473cc4d5a96bc84da9d4080a7b71ea09cdb2a2de3a6f` |
| Layer 13 pilot | `c00edd801e71998aa69ff6e405c25d3ee59b9b1dc8c520b28fa47ba5fc5ceb15` |

## Scope

The result depends on the benchmark equations, controller, initial set, sample-and-hold semantics and numerical implementation. Structural checks and bit agreement do not independently establish numerical soundness. No official competition result, flight certification, novelty or complete 40-second proof is claimed.

[ARCH-COMP 2026 benchmark at the pinned revision](https://github.com/Kiguli/ARCH-COMP2026/tree/d55dcc39f6496720adbf8ffdb7ff8c6e04bb8f26) · [Other research records](https://github.com/begovicy/research-records)

No affiliation with the organizers is claimed. Third-party model assets are excluded. Source licensing remains unsettled.
