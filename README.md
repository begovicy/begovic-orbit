# BEGOVIC ORBIT

**Continuous-time verification of neural-network-controlled dynamical systems**  
Rust | Interval and affine arithmetic | Reproducible research

![Layer-by-layer verification results](figures/coverage.svg)

> Research milestone, 26 December 2026: SAFE_9S_CONDITIONAL. Full coverage of the original initial set for 0-9 seconds of the 40-second ARCH-COMP spacecraft docking benchmark. This is a conditional local research result, not an independent flight-safety certificate.

## Results at a glance

| Metric | Recorded result |
| :--- | ---: |
| Exact covered initial volume | 1/1 |
| Final SAFE leaves | 22,832 |
| Unresolved leaves | 0 |
| Ninth-layer leaf x closed time slabs | 456,640 |
| Ninth-layer evaluations | 27,640 |
| Adaptive splits | 4,808 |
| Zero-Replay root evaluations | 18,024 |
| Full recurrent replay evaluations | 9,616 |
| Final t=9 s checkpoint files | 577 |
| Indexed binary64 endpoints | 4,931,712 |
| Structural/format audit | PASS; 6/6 negative tests |

A 64-leaf **partial-checkpoint Layer 10 pilot** measured 23.4013 s for full recurrent replay and 2.6382 s for checkpoint reuse: 8.8701x with the decoded cache ready, or 2.7500x including t=9 s cache reading, hashing, parsing and decoding. OS cache was not flushed; the inclusive figure excludes the earlier proof chain. All 64 paired states, masks and scores, 1,280 diagnostic margins and 52 SAFE t=10 s endpoints matched bit for bit. Twelve sampled leaves were UNKNOWN. This is not an independent numerical audit, a full Layer 10 run or a cross-tool performance comparison.

## Approach

- Continuous-time plant enclosure: 20 closed 50 ms slabs per one-second sample-and-hold step, Taylor remainder bounds and outward rounding.
- Controller bounds: interval propagation, affine tanh enclosures and backward linear relaxations.
- Recurrent state transfer: 24 generator slots; fold old uncertainty into residuals before recycling four slots with 4 + 4 * (k % 5).
- Zero-Replay: canonical hexadecimal binary64 checkpoints bound to model and parent hashes; newly split children replay from their own geometry.
- Exact rational bisection guided by enclosure-derived heuristic scores, not certified gradients.
- Separate structural auditor: Python Fraction, struct and hashlib; Rust BigRational for exact rational quantities.

## Completed layers

| Prefix | SAFE leaves | Layer leaf x slabs | Exact closure |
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
| 9-10 s | - | - | HOLD |

Each row counts the final partition times its 20 slabs for that layer, not cumulative distinct checks. UNKNOWN is an inconclusive bound, not evidence of a violation.

## Source and evidence

This is a **source snapshot and evidence summary**, not a self-contained reproduction release. The full raw checkpoint chain, upstream model, and numerical result archives are intentionally not included. The recorded checker and auditor require those inputs, so a clean checkout cannot reproduce the full result. See [reproduction instructions](REPRODUCE.md), [Rust source](src/main.rs), [numerical kernel](src/numeric.rs), [auditor source](structural-audit.py) and [recorded structural audit](evidence/structural-audit.json).

Other research: [research-records](https://github.com/begovicy/research-records). Upstream benchmark: [ARCH-COMP 2026](https://github.com/Kiguli/ARCH-COMP2026), pinned commit d55dcc39f6496720adbf8ffdb7ff8c6e04bb8f26. No affiliation with the organizers is claimed.

## Scope

Conditional on the fixed model, equations, initial set, sample-and-hold semantics and numerical implementation. No independent full numerical proof review, novelty, official competition result, physical flight certification or complete 40-second proof is claimed. Layer 10 remains HOLD until the final-archive 64-leaf pilot and 16-child replay test pass. Rust dependencies are pinned, not zero. Third-party model assets are not redistributed. Source licensing must be settled before claiming an open-source release.
