# AutoRL V2

A workbench for training, comparing and evaluating reinforcement learning agents that decide when to replace a cutting tool, using sensor data only.

## Run it

From this folder, using the project's virtual environment:

```
source ../.venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Themes

Use the Theme button at the top right of any page: Dark, Lagoon (light, blue-green) or Coffee (light, warm). The choice lasts until the app is restarted. To change the starting theme, set `DEFAULT` in `themes.py` to `dark`, `lagoon` or `coffee`.

## Pages

| Page | What it does |
|---|---|
| Home | Introduces the problem, the AutoRL pipeline as a flow chart, and how an agent learns. |
| Train | Choose training tools, algorithms, attention mechanisms, steps and seeds. Shows live curves, and training can be stopped and resumed. |
| Compare | Evaluates this session's agents on unseen test data, beside rules that do not learn. Also shows training scores and learning curves. Adds to `Training_Results_V2.xlsx` or downloads a CSV. |
| Evaluate | Runs a saved agent on a test file and shows when it would replace the tool. Adds to `Evaluation_Results_V2.xlsx` or downloads a CSV. |

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit pages, training queue and saving |
| `charts.py` | All Plotly figures |
| `home.py` | Home page graphics, including the flow chart |
| `themes.py` | All colours for the app and charts |
| `rl_core.py` | Training and evaluation, method 2 |
| `rl_pdm.py` | V1 method, plus the parts both versions share: reward values, REINFORCE, two attention layers |
| `batch_train.py` | Separate command-line batch tool. Trains on one tool at a time. Use `-T` for steps and `-R` for the seed. Also needs `matplotlib`, `seaborn` and `scipy`. |
| `.streamlit/config.toml` | Streamlit settings |
| `requirements.txt` | Python packages |

New agents are saved to `models/` in this folder. The app also lists data and agents from the parent AutoRL folder (`data`, `evalaution-data`, `models`, `Pre-trained-Agents`), which it only reads.

Uploaded files go to a temporary folder, with training and test files kept apart. V1 wrote both to `temp_sensor_data.csv`.

## Data format

CSV with a `tool_wear` column and either the IEEE sensors (`force_x`, `force_y`, `force_z`, `vibration_x`, `vibration_y`, `vibration_z`, `acoustic_emission_rms`) or the SIT sensors (`Vib_Spindle`, `Vib_Table`, `Sound_Spindle`, `Sound_table`, `X_Load_Cell`, `Y_Load_Cell`, `Z_Load_Cell`, `Current`). For any other layout, every column except time, `tool_wear` and `ACTION_CODE` is treated as a sensor.

## Method 2: what changed and why

| V1 | Problem | Method 2 |
|---|---|---|
| Training stopped after a number of episodes | Early episodes last about 2 steps, so PPO and REINFORCE stopped before their first update | Every agent gets the same number of steps, with settings that let each algorithm update throughout |
| Every episode started with a new tool | Random exploration replaced it at once, so agents never saw a worn tool | Episodes start at a random point of a tool's life |
| Raw sensor values | Different scales, and noise hid the wear signal | 25-reading rolling average, scaled with training statistics, last 8 readings, small random noise in training |
| One training tool | Agents did not work on other tools | Any number of training tools |
| Evaluation ignored replace signals below 95% of the threshold | An agent that always says replace looked well timed | The first 3 replace signals in a row replace the tool. Nothing counts in the first 24 readings, before the rolling average is ready |
| The score gave its best wear margin to overrun tools | Agents that never replace scored high | Margin points only for a replacement in time |
| Tool usage was a random number if the agent never replaced | Invented results | No value |
| Self-attention normalised across the batch | A decision depended on unrelated time steps | Attention across sensors |
| Temporal attention counted network calls | Its clock never reset | Attention over the last 8 readings |
| `batch_train.py` re-evaluated A2C, DQN and PPO and kept the lowest score, but not REINFORCE | Biased comparison | One evaluation for every model |
| `batch_train.py` accepted ST and MT attention | Not implemented, so a plain agent was trained and labelled as attention | Refused |

V1 and method 2 scores cannot be compared. The Evaluate page can still show the V1 method.

## Recommended settings

Smoke test: 100 steps, 1 seed, only to see that the code runs. Short run: 10,000 steps, 1 seed, learning rate 0.0003. Full training: 50,000 steps, 5 seeds, learning rates 0.0001 and 0.0003. For all: gamma 0.99, training threshold 285, evaluation threshold 300, four SIT training tools (7, 9, 16, 20), which leaves 10, 11, 13, 14 and 15 for testing.

These were chosen on SIT_10 and SIT_11. The tool age option and the 285 threshold were chosen after looking at all five test tools, so confirm them on other tools or with cross-validation before publishing.

## Known limits

1. Preventive maintenance (a fixed schedule) is hard to beat on these files, because the tools wear at similar rates.
2. Sensors alone do not pin down the replacement point. The Z load levels off above wear 200 and differs between tools.
3. `IEEE_03.csv` has different sensors and a row index column, so the app refuses it.
