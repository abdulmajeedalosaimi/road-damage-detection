# M5 feedback revision: reference masks and test failures

**Contributor:** Abdulrahman Alsalmi, 225493  
**Revision:** 30 November 2026  
**Experiment:** `m5_yolo11n_seg_v1`  
**Scope:** teacher feedback Parts 7 and 11 (M5 only).

## What was added

The original submission reviewed six SAM proposals and illustrated selected failures. This revision adds a random visual check of **50 original reference masks**, a complete review of **all 44 test frames with foreground IoU below 0.50**, explicit pattern counts, and a traceable observation for every reviewed frame. The original model, annotations, confidence, test results and teammates' sections are unchanged.

This is a retrospective reporting and annotation-quality review. It is not a new training experiment or a new held-out performance claim. The review was conducted with **Codex AI-assisted visual inspection** of the RGB images, reference masks/contours and prediction error maps. It is not an independent expert annotation adjudication or a second human review. The records identify the reviewer explicitly.

## Part 7: a larger random reference-mask audit

The saved benchmark manifest contains 7,428 frames from 619 videos. With Python `random.Random(20261130)`, we sampled 30 training, 10 validation and 10 test videos without replacement, then selected one of the 12 protocol frames randomly from each selected video. Sorting the IDs and frame indices makes the procedure reproducible. Sampling did not use prediction quality or IoU. The resulting sample contains **50 different videos**, avoiding repeated adjacent frames of the same clip in this audit.

We compared each original RGB frame with its reference raster and a contour overlay at the benchmark resolution, 640 x 640. Selected uncertain examples were also inspected at full pixel resolution. These are **original dataset reference masks**, not the six SAM-generated proposals from the previous exercise. Foreground decoding remains grayscale >127 followed by nearest-neighbour resizing. The dataset contains only binary pothole/background labels.

The following categories are visual triage judgments:

- **No obvious mismatch:** the mask appears to follow the visible cavity, with no clearly displaced or missing region noticed at this resolution. This does not certify every boundary pixel.
- **Boundary/extent concern:** a visible contour or included/excluded region merits closer annotation review. A concern is not a confirmed labelling error.
- **Uncertain from this frame:** weak contrast, shadows, a wet halo, or truncation prevents confident judgment of the intended extent.

| Review outcome | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| No obvious mismatch | 17 | 7 | 5 | **29** |
| Boundary/extent concern | 4 | 1 | 1 | **6** |
| Uncertain from this frame | 9 | 2 | 4 | **15** |
| Total | 30 | 10 | 10 | **50** |

Examples: R14 (train 0240, frame 17) follows a clear water-filled cavity. R16 (train 0256, frame 9) covers only a small part of the left visible depression and merits an extent check. R25 (train 0528, frame 17) has a broad upper extension with weak image boundaries, so its exact extent remains uncertain. The CSV records a separate observation and action for all 50 cases, including the six flagged boundary cases R08, R13, R16, R30, R36 and R42.

**Conclusion and action.** Most sampled masks have no obvious mismatch, but the sample does not establish uniformly reliable annotation boundaries. The 6 boundary concerns and 15 uncertain cases should receive independent review using neighbouring frames and a written cavity-versus-rim convention. All original reference masks remain intact; none was corrected, removed or replaced in this revision. The counts describe this stratified sample and this reviewer, not pixel accuracy or an estimated dataset-wide annotation error rate. Test examples were inspected after model selection for reporting only.

## Part 11: complete census of low-IoU test frames

We selected every row of the saved test results with foreground IoU <0.50: **44 of 1,476 frames (2.98%)**, spanning **16 of 123 test videos**. We restored the original frames from the same source archive and decoded the saved prediction masks. For all 44 cases, TP, FP and FN exactly match the original per-frame CSV. We did not rerun inference.

Every case was inspected visually and assigned one mutually exclusive **descriptive** pattern. TP means predicted pothole pixels that overlap reference foreground; FP means extra predicted foreground relative to the reference; FN means missed reference foreground. Apply these rules in order:

1. TP = 0: **No foreground overlap**.
2. Otherwise, FP >= 2 x FN: **Excess foreground dominates**.
3. Otherwise, FN >= 2 x FP: **Missed foreground dominates**.
4. Otherwise: **Mixed excess and missed foreground**.

The factor-of-two rule is a declared post-test diagnostic convention, not a threshold used to select or improve the model. It makes the tally reproducible instead of relying on an unspecified visual impression of which error dominates.

| Descriptive pattern | Frames | Share of 44 | Distinct videos |
|---|---:|---:|---:|
| Excess foreground dominates | **35** | 79.55% | 13 |
| Missed foreground dominates | **3** | 6.82% | 2 |
| Mixed excess and missed foreground | **4** | 9.09% | 1 |
| No foreground overlap | **2** | 4.55% | 2 |
| Total | **44** | 100% before rounding | **16 overall** |

Video counts are not additive across categories because a video can show more than one pattern. Video 0618 contributes 12 of the 44 frames (27.27%), all with excess foreground. Thus, these are **44 failed frames, not 44 independent scenes or potholes**. Per-video counts are supplied separately.

The gallery and CSV cover **F01-F44 with no omitted cases**. Typical observations include expansion beyond a reference region, additional detached predicted regions, missed right-hand portions, and displacement between the prediction and reference. Representative examples are F12 (0285/f43, excess), F13 (0292/f04, missed), F21 (0488/f34, mixed) and F07 (0188/f00, no overlap).

**Alignment caution: video 0488.** In frames 30, 34, 38, 43 and 47, the visible cavity/prediction lies increasingly above the reference contour. At frame 47, prediction and reference are disjoint: TP=0, FP=39,069 and FN=34,601. Yet the predicted and reference image-area shares are 9.54% and 8.45%, so area error alone hides the spatial mismatch. The reference being below the apparent cavity raises an annotation/alignment concern; the evidence does not establish its cause. We retain this case in the census and the original benchmark rather than silently correcting or excluding it.

**What we can and cannot conclude.** Excess foreground relative to the supplied references is the most frequent pattern under the declared rule. Water, dark surface patches, low contrast and boundary ambiguity are visual conditions in examples; their causal effects were not isolated. No controlled lighting, resolution, augmentation or label-correction experiment was performed. A future experiment should first adjudicate flagged annotations, then test one change on validation, keeping a new final test evaluation separate. This revision does not claim that the proposed remedies have improved performance.

## Preserved results and evidence integrity

- Selected confidence: 0.05; NMS IoU: 0.70; input/evaluation resolution: 640 x 640.
- Test mask mAP50-95: 0.68555; mean IoU: 0.90102; foreground Dice: 0.90409; area MAE: 1.84448 percentage points.
- Selected checkpoint SHA-256: `5fb5f6925489060792d160f4a04bc3620c0b59a5de5aba013f2e6f5523254d44`.
- The 50 random cases and 44 failures overlap in one frame, giving **93 unique images**. All 93 RGB and all 93 reference PNG file fingerprints match the original manifest exactly.
- All 44 cached prediction pixel counts match the saved test evaluation. Original masks, models, split assignments and test summaries are unchanged.

## Files for checking this revision

- `reference_mask_review_50.csv`: all 50 reference judgments, IDs, observations and retained-mask actions.
- `failure_review_all_44.csv`: all 44 patterns, exact confusion counts and observations.
- `reference_review_counts.csv`, `failure_pattern_counts.csv`, `failure_counts_by_video.csv`: reproducible tallies.
- `random_reference_sample.csv`, `restoration_checks.csv`, `evidence_metadata.json`: sampling and integrity evidence.
- `figures/reference_01.jpg` through `reference_10.jpg`: complete reference gallery (R01-R50).
- `figures/failure_01.jpg` through `failure_11.jpg`: complete error gallery (F01-F44).
- `review_summary.json`: review protocol, counts and limitations.
- `M5_Feedback_Review.pdf`: summary and complete visual review appendix in the Drive/submission package; the repository provides the same cases in CSVs and gallery images.

The original six-frame SAM exercise and laboratory comparisons remain valid as their own exercises. The present 50-frame reference audit addresses the separate annotation-quality deduction. Performance on vehicle-mounted detector crops is still outside this benchmark; this revision does not claim to solve that separate domain-transfer question.
