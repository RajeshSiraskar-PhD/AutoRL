## Application Dependencies

`app.py` is the Streamlit front end. It imports `rl_pdm.py` for the reinforcement-learning backend. The app accepts sensor data through CSV upload controls and does not automatically load the repository’s archived datasets.

| File | Purpose |
|---|---|
| [`app.py`](app.py) | Streamlit UI for uploading sensor data, configuring and running training, comparing models, and evaluating them. The app’s CSS is embedded in this file. |
| [`rl_pdm.py`](rl_pdm.py) | Backend for the reinforcement-learning environment, model training and evaluation, and plotting. |
| [`temp_sensor_data.csv`](temp_sensor_data.csv) | Working CSV file used for uploaded sensor data. Uploads overwrite it, so it is not a fixed dataset requirement. |
| [`batch_train.py`](batch_train.py) | Separate command-line batch-training tool. It also uses `rl_pdm.py`, but is not imported by the Streamlit app. |

### Python Packages

The app and backend use these third-party packages:

- `streamlit`
- `pandas`
- `numpy`
- `plotly`
- `gymnasium`
- `stable-baselines3`
- `torch`
- `openpyxl` — used for Excel read/write features.

Python standard-library modules such as `os`, `datetime`, `json`, `typing`, and `pathlib` do not need separate installation. Pylance did not resolve `openpyxl` in the selected environment; Excel features may require it to be installed.

### Data and HTML/CSS Files

- [`evalaution-data/`](evalaution-data/) contains 12 CSV files that can be uploaded manually; the app does not load them automatically.
- [`Z-Folders/`](Z-Folders/) contains archived datasets, results, and historical project files. These are not automatically loaded by the app.
- The backend generates HTML training-curve plots. Existing HTML files in the repository are stored outputs, not app inputs.
- The app has no separate CSS files; its styles are embedded in `app.py`.

The workspace contains 38 Python files, 221 CSV files, and 101 HTML files, including historical files in archive folders. The runtime files listed above describe the current app dependency chain.