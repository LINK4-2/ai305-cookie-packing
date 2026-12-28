# AI305 Group 7 | Grasp-Phase Sampling for ACT

**Experiment lead** Fengyuan Mo  
**Experiment completed** December 20, 2026 (UTC+8)

## 1. Research question

In the original benchmark, the scripted expert fully succeeded in 9 of 10 episodes across the two sparse scenarios. ACT finished all 10 episodes with an empty target box. In nine episodes, the final source-box count equaled its initial count. The median demonstration length in the original training set was 5,085 steps for `sparse-exact-ten` and 423 steps for standard 2×5. The first 160 steps of each demonstration accounted for 3.14% and 37.83% of the respective tasks’ training frames. This suggested that uniform frame sampling could underrepresent the first grasp in long demonstrations. We tested whether oversampling early frames or frames around gripper closure reduced zero-cookie episodes in the sparse scenarios, and measured the effect on standard scenarios. [Original benchmark](EXPERIMENTS.md)

## 2. Design and verification

We collected 448 successful expert demonstrations across 14 basic scenarios using the pinned A3 simulator. We split by complete episode, yielding 400 training demonstrations (408,683 frames) and 48 validation demonstrations (49,021 frames). All three runs used the same dataset, normalization statistics, training seed (3051407), ACT architecture, and batch size (32). Each run completed 22,000 updates, and we selected checkpoints by action mean absolute error (MAE) on fixed validation anchors. Each policy executed eight actions per prediction and ran on the same 80 evaluation episodes with identical tasks, seeds, and step limits. [Data and run instructions](README.md) · [Evaluation protocol](results/protocol.json)

| Sampling scheme | Training anchors for each target task |
|---|---|
| Uniform baseline | Draw uniformly from all training frames for the task. |
| First 160 steps | Draw 25% from the first 160 frames of the demonstrations and 75% from the full task pool. |
| Gripper closure window | Draw 25% from windows extending 40 steps on either side of closure events and 75% from the full task pool. |

The target tasks were `sparse-exact-ten`, `2x10-sparse-exact-twenty`, `partial-gaps`, and `2x10-partial-gaps`. We defined a closure event as a downward crossing of the left gripper command below 0.50 for `sparse-exact-ten` and 0.75 for the other three tasks. We clipped windows to the episode boundaries and counted overlapping frames once. Each of the 28 successful demonstrations per task contained 10, 4, 2, and 4 detected events, respectively. Visual or trajectory evidence is needed to establish whether a command led to a grasp or lift.

The 224 validation anchors matched the original sampler exactly in all three runs. Task order, task quotas, and anchors for the other tasks also matched. Each modified sampler drew exactly 11,000 of the 44,000 anchors for each target task from its designated candidate pool. Full-pool draws could also land in the candidate pool. For example, the share of `sparse-exact-ten` anchors in the first 160 steps increased from 1,377/44,000 (3.13%) with uniform sampling to 12,036/44,000 (27.35%) with first-160-step sampling.

## 3. Closed-loop results

A zero-cookie episode ended with an empty target box. Full success follows the simulator’s `success` flag. Total cookies is the sum of final target-box counts across episodes.

| Metric | Uniform | First 160 steps | Closure window |
|---|---:|---:|---:|
| Overall full success | 3/80 | **9/80** | 5/80 |
| Overall zero-cookie episodes | 33/80 | 33/80 | **30/80** |
| Overall total cookies | 324 | 354 | **426** |
| Sparse scenarios, full success | 0/10 | 0/10 | 0/10 |
| Sparse scenarios, zero-cookie episodes | 10/10 | 10/10 | 10/10 |
| Partial-gap scenarios, full success | 0/10 | **1/10** | 0/10 |
| Partial-gap scenarios, zero-cookie episodes | 5/10 | 4/10 | **3/10** |
| Partial-gap scenarios, total cookies | 39 | 43 | **59** |
| Standard 2×5, full success | 3/10 | **4/10** | 3/10 |
| Standard 2×5, zero-cookie episodes | 3/10 | **0/10** | **0/10** |
| Standard 2×5, total cookies | 62 | 77 | **81** |
| Standard 2×10, full success | 0/10 | 0/10 | 0/10 |
| Standard 2×10, zero-cookie episodes | **8/10** | 10/10 | **8/10** |
| Standard 2×10, total cookies | **25** | 0 | 22 |
| Best validation MAE | **0.004594** | 0.005003 | 0.004830 |

## 4. Interpretation and limitations

All 10 sparse-scenario episodes ended with an empty target box under each sampler. Final counts leave the failure stage unresolved across approach, closure, lift, transport, and placement. A decrease in the source-box count can also result from a dropped cookie.

First-160-step sampling yielded six more full successes overall and one additional full success in the partial-gap scenarios. Standard 2×10 regressed to 10/10 zero-cookie episodes. Closure-window sampling yielded three fewer zero-cookie episodes overall and 102 more cookies in the target box. In the partial-gap scenarios, zero-cookie episodes fell from five to three.

The comparison uses the uniform model trained on the same newly collected demonstrations. That baseline achieved 3/80 full successes, while the historical ACT benchmark recorded 9/80. Each scheme used one training seed, so the observed differences describe this run. The closure thresholds and 40-step windows were chosen from the action signals. Independent visual validation remains pending.

## 5. Experiment records

The server experiment root is `/data/AI305/ai305group7/cookie-packing-base14/`. Sampling verification is recorded in `logs/sampling-audit.json`, and the training and evaluation log is `logs/sampling.log`.

The three run directories are `runs/act-sampling-uniform/act/`, `runs/act-sampling-early160/act/`, and `runs/act-sampling-closure/act/`. Each contains `done.json` for training and checkpoint metadata, `summary.json` for scenario totals, and `episodes/` for individual results.
