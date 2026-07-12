### Analysis Report -- Date: 12-Jul-2026
==========================================================================================

Configured alpha threshold: 0.05

#### PART: SIT
------------------------------------------------------------------------------------------
Schema: SIT
Table: Mean +/- Std Dev of Eval_Score
| RL Algo | Baseline | NW | TP | SA | MH |
|---|---|---|---|---|---|
| A2C | 0.2456 +/- 0.0043 | 0.2456 +/- 0.0043 | 0.2456 +/- 0.0043 | 0.3130 +/- 0.2040 | 0.2456 +/- 0.0043 |
| DQN | 0.2456 +/- 0.0043 | 0.2456 +/- 0.0043 | 0.2456 +/- 0.0043 | 0.2456 +/- 0.0043 | 0.2456 +/- 0.0043 |
| PPO | 0.6313 +/- 0.3347 | 0.7132 +/- 0.3172 | 0.5771 +/- 0.3337 | 0.6089 +/- 0.3305 | **0.8004** +/- 0.2694 |
| REINFORCE | 0.4907 +/- 0.3108 | **0.8646** +/- 0.2032 | 0.6406 +/- 0.3355 | 0.6997 +/- 0.3171 | 0.7917 +/- 0.2738 |

Special Focus (PPO and REINFORCE):
| RL Algo | Baseline | NW | TP | SA | MH |
|---|---|---|---|---|---|
| PPO | 0.6313 +/- 0.3347 | 0.7132 +/- 0.3172 | 0.5771 +/- 0.3337 | 0.6089 +/- 0.3305 | **0.8004** +/- 0.2694 |
| REINFORCE | 0.4907 +/- 0.3108 | **0.8646** +/- 0.2032 | 0.6406 +/- 0.3355 | 0.6997 +/- 0.3171 | 0.7917 +/- 0.2738 |

- Best overall WITHOUT attention: PPO (mean=0.6313)
- Best overall WITH attention: REINFORCE (mean=0.7492)

Statistical tests and inferences (one-tailed Welch t-test, REINFORCE > PPO):
- Baseline: t=-2.9224, p=0.9980, n(REINFORCE)=90, n(PPO)=90 -> claim 'REINFORCE performs better than PPO' is not supported at alpha=0.05.
- With attention: t=3.1941, p=0.0007, n(REINFORCE)=360, n(PPO)=360 -> claim **'REINFORCE performs better than PPO' is supported** at alpha=0.05.


#### PART: IEEE
------------------------------------------------------------------------------------------
Schema: IEEE
Table: Mean +/- Std Dev of Eval_Score
| RL Algo | Baseline | NW | TP | SA | MH |
|---|---|---|---|---|---|
| A2C | 0.6805 +/- 0.3022 | 0.4322 +/- 0.2753 | 0.3565 +/- 0.2496 | 0.2729 +/- 0.1281 | 0.7424 +/- 0.2695 |
| DQN | 0.5096 +/- 0.3171 | 0.2360 +/- 0.0016 | 0.2360 +/- 0.0016 | 0.2360 +/- 0.0016 | 0.2878 +/- 0.1811 |
| PPO | 0.8056 +/- 0.2174 | 0.8343 +/- 0.1867 | 0.7608 +/- 0.2641 | 0.8044 +/- 0.2174 | 0.8232 +/- 0.1870 |
| REINFORCE | 0.7845 +/- 0.2434 | 0.8008 +/- 0.2186 | 0.8848 +/- 0.0737 | 0.8860 +/- 0.0708 | 0.8559 +/- 0.1443 |

Special Focus (PPO and REINFORCE):
| RL Algo | Baseline | NW | TP | SA | MH |
|---|---|---|---|---|---|
| PPO | 0.8056 +/- 0.2174 | **0.8343** +/- 0.1867 | 0.7608 +/- 0.2641 | 0.8044 +/- 0.2174 | 0.8232 +/- 0.1870 |
| REINFORCE | 0.7845 +/- 0.2434 | 0.8008 +/- 0.2186 | **0.8848** +/- 0.0737 | 0.8860 +/- 0.0708 | 0.8559 +/- 0.1443 |

Best overall WITHOUT attention: PPO (mean=0.8056)
Best overall WITH attention: REINFORCE (mean=0.8569)

Statistical tests and inferences (one-tailed Welch t-test, REINFORCE > PPO):
- Baseline: t=-0.3225, p=0.6257, n(REINFORCE)=25, n(PPO)=25 -> claim 'REINFORCE performs better than PPO' is not supported at alpha=0.05.
- With attention: t=1.9865, p=0.0243, n(REINFORCE)=100, n(PPO)=100 -> claim **'REINFORCE performs better than PPO' is supported** at alpha=0.05.
Displaying figures independently from results/:

Figure: results/Ablation_Study_Algo_IEEE.jpg