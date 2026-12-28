# Fengyuan Mo | Report and slide inserts

## Report, pages 7–9

The report already contains the sampling design in Section 7 and results in Section 8. Place the exposure chart after Table 5 and the full-success chart near Table 6 if space permits. Place the expert frames beside the window definition or in the appendix. In Appendix A, add a reference to the separate sampling code archive and its 240 episode reports.

> First-160-step sampling achieved 9/80 full successes (11.25%) versus 3/80 (3.75%) for the matched uniform baseline, a gain of 7.5 percentage points. The historical ACT reference also achieved 9/80. Closure-window sampling achieved 5/80 full successes and the highest aggregate final target-box count (426 cookies). All three samplers ended with empty targets in all 10 sparse episodes. Each scheme used a single training seed.

## Slide 14 | Changing which frames ACT sees during training

- We changed sampling in four tasks, covering sparse and partial-gap layouts at both capacities.
- We drew 25% of anchors per target task from either the first 160 steps or within 40 steps of a gripper closing command. The remaining 75% came from the full task pool.
- In sparse 2x5, actual first-160 coverage rose from 3.13% to 27.35%.
- Same data, 224 validation anchors, and 22,000 updates per model.

Use 02-early-anchor-exposure.png. The realized coverage includes draws from the full task pool.

## Slide 15 | First-160-step sampling reached 11.25% full success

- Uniform 3/80 (3.75%), first 160 steps 9/80 (11.25%), closure window 5/80 (6.25%).
- First-160-step sampling gained six full successes against the matched baseline and tied the historical ACT score.
- All three schemes had 10/10 empty sparse episodes. First-160-step sampling also had 10/10 empty standard 2x10 episodes.
- Closure sampling retained the most cookies at episode end (426 across 80 episodes).

Use 01-full-success.png. The three groups share the same 80 task-seed pairs.

## Optional backup visual

03-expert-gripper-frames.png shows the front and left-wrist cameras in sparse 2x5 expert demonstration seed 480000. Frame 46 is the first downward crossing of the left-gripper command through 0.50. Frame indices are zero-based. The example illustrates how the window is anchored to a command signal.
