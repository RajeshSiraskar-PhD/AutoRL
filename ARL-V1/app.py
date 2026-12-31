# ---------------------------------------------------------------------------------------
# AutoRL: Auto-train Predictive Maintenance Agents
# Author: Rajesh Siraskar
# Web-UX code
# V.5.1: 30-Dec-2026 V5 with the ARL-V2 look. rl_pdm.py and batch_train.py are the V5 originals.
# V.5.3: 30-Dec-2026 STEP 2: REINFORCE minibatches, scaled inputs, tool age
# V.5.2: 30-Dec-2026 STEP 1: train by timesteps instead of episodes
# V.5.0: 22-Feb-2026 Re-baselined version
# ---------------------------------------------------------------------------------------
"""
Streamlit front end for the original (V1) method, kept for a before and after comparison with ARL-V2.
Pages are functions at the bottom of this file. Figures are in charts.py, landing page graphics in
home.py and colours in themes.py. Training, attention, scoring and evaluation are in rl_pdm.py, where the
changes made while learning are marked STEP 1, STEP 2 and so on.
"""
import os
import re
import tempfile
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import streamlit as st

import charts
import home
import themes

HERE = Path(__file__).resolve().parent
# rl_pdm saves to a relative "models" folder. Pin the working directory so that output always
# lands beside this file, wherever Streamlit was started from.
os.chdir(HERE)

import rl_pdm  # noqa: E402

st.set_page_config(page_title="AutoRL", page_icon=":material/build_circle:", layout="wide")

# --- THEME ---
if themes.apply(themes.DEFAULT):
    # Streamlit sends theme settings at the start of a run, so one more run is needed. It happens at
    # the end of this file, because rerunning before the widgets are drawn would reset them.
    st.session_state["theme_changed"] = True
charts.use_theme(themes.colors(), themes.chart_surface(themes.colors()))
st.html(themes.css())

# --- CONSTANTS ---
ALGORITHMS = ["PPO", "A2C", "DQN", "REINFORCE"]
ATTENTION = {  # backend name -> label
    "Temporal": "Temporal",
    "MultiHead": "Multi-head",
    "SelfAttn": "Self-attention",
    "NW": "Nadaraya-Watson",
}
PIPELINES = {
    "autorl": "AutoRL",
    "base": "Base",
    "attention": "Attention",
}
PIPELINE_HELP = {
    "autorl": "Trains every base agent, picks the best score, then adds each attention mechanism to that one.",
    "base": "Trains every algorithm without attention.",
    "attention": "Trains every algorithm with every attention mechanism.",
}
SENSOR_COUNT = {"IEEE": 7, "SIT": 8}
# Read-only sample data. The original project folder is one level up from ARL-V1.
DATA_FOLDERS = ["data", "evalaution-data"]
MODEL_FOLDERS = ["models", "Pre-trained-Agents"]
TRAINING_XLSX = HERE / "Model_Training_Results.xlsx"
EVALUATION_XLSX = HERE / "Evaluation_Results.xlsx"
HAS_EXCEL = find_spec("openpyxl") is not None


# $$$ Show hyper-params
DEFAULTS = {
    "pipeline": "autorl",
    "algorithms": ALGORITHMS,
    "attention": list(ATTENTION),
    "timesteps": 50_000,
    "use_age": True,
    "lr_text": "1e-4, 5e-4, 1e-3",
    "gamma_text": "0.95, 0.99",
    "activation": "ReLU",
    "threshold": 300,           # $$$. 285 for training, 300 for inference
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
    # Re-assigning keeps a widget's value while another page is open.
    st.session_state[key] = st.session_state[key]

ss = st.session_state
ss.setdefault("results", [])       # successful and failed training results, in order
ss.setdefault("run", None)         # the training queue, see start_run()
ss.setdefault("train_data", None)  # {'name', 'path'}
ss.setdefault("eval_data", None)
ss.setdefault("evaluation", None)  # {'model', 'data', 'result'}
ss.setdefault("colors", {})
if "workdir" not in ss:
    ss.workdir = tempfile.mkdtemp(prefix="autorl_")


# --- DATA ---
@st.cache_data(show_spinner=False)
def read_data(path, mtime):
    return pd.read_csv(path)


def load_data(dataset):
    return read_data(dataset["path"], os.path.getmtime(dataset["path"]))


def schema_of(columns):
    if "force_x" in columns and "acoustic_emission_rms" in columns:
        return "IEEE"
    if "Vib_Spindle" in columns and "Sound_Spindle" in columns:
        return "SIT"
    return "UNKNOWN"


def sensor_columns(data):
    return [c for c in data.columns if c.lower() not in ("time", "tool_wear", "action_code")]


def fits_schema(data, schema):
    """Agents read sensors by position, so a file with other column names still fits if the count matches."""
    found = schema_of(data.columns)
    if schema not in SENSOR_COUNT or found == schema:
        return True
    return found == "UNKNOWN" and len(sensor_columns(data)) == SENSOR_COUNT[schema]


def data_problem(dataset):
    """Return a message if the file cannot be used, else None."""
    try:
        data = load_data(dataset)
    except Exception as e:
        return f"{dataset['name']} could not be read as a CSV file: {e}"
    if "tool_wear" not in data.columns:
        return f"{dataset['name']} has no tool_wear column. Training and evaluation both need it."
    if len(data) < 2:
        return f"{dataset['name']} has no usable rows."
    text = [c for c in sensor_columns(data) + ["tool_wear"] if not pd.api.types.is_numeric_dtype(data[c])]
    if text:
        return f"{dataset['name']} has non-numeric values in: {', '.join(text)}."
    gaps = [c for c in sensor_columns(data) + ["tool_wear"] if data[c].isna().any()]
    if gaps:
        return f"{dataset['name']} has missing values in: {', '.join(gaps)}."
    return None


def data_library():
    """CSV files in the known data folders, here and in the parent project."""
    found = {}
    for root in (HERE, HERE.parent):
        for folder in DATA_FOLDERS:
            for path in sorted((root / folder).rglob("*.csv")):
                found.setdefault(f"{path.stem}  ({folder})", str(path))
    return found


def data_picker(slot, schema=None, disabled=False):
    """Choose a CSV from the project folders or upload one. Stores it in session_state[slot]."""
    library = data_library()
    if schema in ("IEEE", "SIT"):
        library = {k: v for k, v in library.items()
                   if fits_schema(read_data(v, os.path.getmtime(v)), schema)}
    source = "Upload"
    if library:
        source = st.segmented_control("Data source", ["Project files", "Upload"], default="Project files",
                                      key=f"{slot}_source", label_visibility="collapsed",
                                      disabled=disabled) or "Project files"
    if source == "Project files":
        names = list(library)
        current = ss[slot]["path"] if ss[slot] else None
        index = next((i for i, n in enumerate(names) if library[n] == current), None)
        choice = st.selectbox("Data file", names, index=index, placeholder="Choose a file",
                              key=f"{slot}_file_{schema}", disabled=disabled)
        if choice:
            ss[slot] = {"name": Path(library[choice]).stem, "path": library[choice]}
        elif current and current not in library.values() and not current.startswith(ss.workdir):
            ss[slot] = None  # chosen for a different machine type
    else:
        upload = st.file_uploader("Sensor data (CSV)", type="csv", key=f"{slot}_upload", disabled=disabled)
        if upload is not None:
            # Training and test uploads go to separate folders, so one can never replace the other.
            folder = Path(ss.workdir) / slot
            folder.mkdir(parents=True, exist_ok=True)
            stem = re.sub(r"[^\w\-]+", "_", Path(upload.name).stem)
            path = folder / f"{stem}.csv"
            content = upload.getvalue()
            if not path.exists() or path.read_bytes() != content:
                path.write_bytes(content)
            ss[slot] = {"name": stem, "path": str(path)}
        elif ss[slot]:
            st.caption(f"Using {ss[slot]['name']}")
    return ss[slot]


# --- MODELS ---
def model_folders():
    """Folders that hold saved agents: known names first, then any other folder beside this file."""
    folders = {}
    for root in (HERE, HERE.parent):
        for name in MODEL_FOLDERS:
            if any((root / name).glob("*.zip")):
                folders[name if root == HERE else f"{name} (main project)"] = str(root / name)
    for path in sorted(HERE.iterdir()):
        if path.is_dir() and path.name not in MODEL_FOLDERS and not path.name.startswith((".", "__")):
            if any(path.glob("*.zip")):
                folders[path.name] = str(path)
    return folders


def schema_of_model(name, meta):
    text = str(meta.get("training_data") or name).upper()
    return next((s for s in ("IEEE", "SIT") if s in text), "UNKNOWN")


# --- INPUT PARSING ---
def parse_numbers(text, low, high, high_ok):
    """Parse '0.001, 0.0005'. Returns (values, error)."""
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            number = float(part)
        except ValueError:
            return [], f"'{part}' is not a number."
        if not (low < number < high or (high_ok and number == high)):
            return [], f"{part} must be above {low:g} and {'at most' if high_ok else 'below'} {high:g}."
        if number not in values:
            values.append(number)
    return values, None if values else "Enter at least one value."


# --- TRAINING QUEUE ---
def make_task(algo, lr, gamma, attention=None):
    label = algo + (f" + {ATTENTION[attention]}" if attention else "")
    return {"algo": algo, "lr": lr, "gamma": gamma, "attention": attention,
            "label": label, "status": "Waiting", "score": None}


def start_run(lrs, gammas):
    """Button callback: snapshot the settings and build the queue."""
    grid = [(a, lr, g) for a in ss.algorithms for lr in lrs for g in gammas]
    if ss.pipeline == "attention":
        tasks = [make_task(a, lr, g, att) for a, lr, g in grid for att in ss.attention]
    else:
        tasks = [make_task(a, lr, g) for a, lr, g in grid]
        ss.results, ss.colors = [], {}
    ss.run = {
        "state": "running",
        "pipeline": ss.pipeline,
        "data": dict(ss.train_data),
        "timesteps": int(ss.timesteps),
        "use_age": bool(ss.use_age),
        "threshold": float(ss.threshold),
        "attention": list(ss.attention),
        "tasks": tasks,
        "best": None,
        "first_result": len(ss.results),
    }


def stop_run():
    if ss.run and ss.run["state"] == "running":
        ss.run["state"] = "stopped"
        for task in ss.run["tasks"]:
            if task["status"] == "Training":
                task["status"] = "Waiting"


def resume_run():
    ss.run["state"] = "running"


def is_running():
    return bool(ss.run and ss.run["state"] == "running")


def good_results(results=None):
    return [r for r in (ss.results if results is None else results) if "error" not in r]


def result_name(result):
    return f"{result['Label']} (α {result['LR']:g}, γ {result['Gamma']:g})"


def add_attention_phase(run):
    """AutoRL phase 2: attention variants of the best base agent."""
    base = good_results(ss.results[run["first_result"]:])
    if run["pipeline"] != "autorl" or run["best"] or not base or not run["attention"]:
        return
    best = max(base, key=lambda r: r["Weighted Score"])
    run["best"] = result_name(best)
    run["tasks"] += [make_task(best["Agent"], best["LR"], best["Gamma"], att) for att in run["attention"]]


def show_queue(slot, tasks):
    slot.dataframe(pd.DataFrame([{
        "Agent": t["label"], "Status": t["status"],
        "Score": "" if t["score"] is None else f"{t['score']:.3f}",
        "Timesteps": "" if t.get("steps") is None else f"{t['steps']:,}",
        "Updates": "" if t.get("updates") is None else str(t["updates"]),
        "α": f"{t['lr']:g}", "γ": f"{t['gamma']:g}",
    } for t in tasks]), hide_index=True)


def execute_run():
    """Work through the queue. Any click reruns the script, which ends this loop between updates."""
    run = ss.run
    # The previous page state stays on screen, dimmed, until a script ends. Hide it during the run.
    st.html('<style>.stMain [data-stale="true"], '
            '.stMain [data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) { display: none; }</style>')
    # The same module settings that the original app changed before training.
    rl_pdm.TIMESTEPS = run["timesteps"]
    rl_pdm.USE_TOOL_AGE = run["use_age"]
    rl_pdm.WEAR_THRESHOLD = run["threshold"]

    head, stop = st.columns([4, 1], vertical_alignment="center")
    progress = head.empty()
    stop.button("Stop training", on_click=stop_run, width="stretch", icon=":material/stop_circle:")
    live, queue = st.columns([3, 2], gap="medium")
    title, chart = live.empty(), live.empty()
    table = queue.empty()

    for task in run["tasks"]:
        if task["status"] == "Training":  # left over from an interrupted pass
            task["status"] = "Waiting"

    i = 0
    while True:
        if i >= len(run["tasks"]):
            add_attention_phase(run)
            if i >= len(run["tasks"]):
                break
        task = run["tasks"][i]
        i += 1
        if task["status"] != "Waiting":
            continue
        task["status"] = "Training"
        done = sum(t["status"] in ("Done", "Failed") for t in run["tasks"])
        total = len(run["tasks"])

        def on_update(_, metrics, task=task, done=done, total=total):
            episodes = len(metrics["rewards"])
            share = min(1.0, metrics["steps"] / run["timesteps"])
            progress.progress(min(1.0, (done + share) / total),
                              text=f"Agent {done + 1} of {total}: {task['label']}, "
                                   f"timestep {metrics['steps']:,} of {run['timesteps']:,}, episode {episodes:,}"
                                   f". Learning updates so far: {metrics['updates']}")
            chart.plotly_chart(charts.training_curves(
                [{"name": task["label"], "color": charts.SERIES[0], "metrics": metrics}], height=520),
                theme=None, key=f"live_{len(ss.results)}_{episodes}")

        progress.progress(done / total, text=f"Agent {done + 1} of {total}: {task['label']}, starting")
        title.subheader(f"Training {task['label']}")
        show_queue(table, run["tasks"])

        result = rl_pdm.train_single_model(run["data"]["path"], task["algo"], task["lr"], task["gamma"],
                                           on_update, attention_type=task["attention"],
                                           data_filename=run["data"]["name"])
        result.update({"Attention": task["attention"], "Label": task["label"], "Data": run["data"]["name"],
                       "Episodes": result.get("Episodes run"), "Tool age": run["use_age"]})
        ss.results.append(result)
        task["status"] = "Failed" if "error" in result else "Done"
        task["score"] = result.get("Weighted Score")
        task["steps"], task["updates"] = result.get("Timesteps"), result.get("Updates")
        show_queue(table, run["tasks"])

    run["state"] = "done"
    st.rerun()


# --- SAVING ---
def append_to_excel(path, rows, id_column=None):
    """Add rows to a results workbook, keeping whatever is already in it."""
    new = pd.DataFrame(rows)
    old = pd.read_excel(path) if path.exists() else None
    if id_column:
        first = 0
        if old is not None and id_column in old and old[id_column].notna().any():
            first = int(old[id_column].max()) + 1
        new.insert(0, id_column, range(first, first + len(new)))
    combined = new if old is None else pd.concat([old, new], ignore_index=True)
    combined.to_excel(path, index=False, sheet_name="Results")


def save_buttons(rows, path, csv_name, key, id_column=None):
    left, right, _ = st.columns([1, 1, 2])
    if left.button("Add to Excel log", key=f"{key}_xlsx", disabled=not HAS_EXCEL, width="stretch",
                   icon=":material/table_view:",
                   help=f"Appends to {path.name} in the app folder." if HAS_EXCEL
                   else "Needs the openpyxl package: pip install openpyxl"):
        try:
            append_to_excel(path, rows, id_column)
            st.toast(f"Added {len(rows)} row{'s' if len(rows) != 1 else ''} to {path.name}",
                     icon=":material/check:")
        except Exception as e:
            st.error(f"{path.name} was not updated: {e}. If it is open in Excel, close it and try again.")
    right.download_button("Download CSV", pd.DataFrame(rows).to_csv(index=False), file_name=csv_name,
                          mime="text/csv", key=f"{key}_csv", width="stretch", icon=":material/download:")


def training_rows(results):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [{
        "Date": now, "Agent": r["Agent"], "Training data": r["Data"], "Episodes": r["Episodes"],
        "Tool age as input": r["Tool age"], "LR": r["LR"], "Gamma": r["Gamma"],
        "Avg Wear Margin": r["Avg Wear Margin"], "Avg Reward": r["Avg Reward"],
        "Avg Violations": r["Avg Violations"], "Avg Replacements": r["Avg Replacements"],
        "T_ss": r["T_ss"], "Sigma_ss": r["Sigma_ss"], "Weighted Score": r["Weighted Score"],
        "Model file name": r["model_filename"], "Timesteps": r["Timesteps"], "Policy updates": r["Updates"],
    } for r in results]


def evaluation_row(evaluation):
    result, meta = evaluation["result"], evaluation["result"].get("training_metadata", {})
    get = lambda key: meta.get(key, "N/A")  # noqa: E731
    return {
        "Date-Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Model Name": evaluation["model"], "Test File": evaluation["data"],
        "Algorithm": get("algorithm"), "Attention Mechanism": meta.get("attention_mechanism") or "None",
        "Training Data": get("training_data"), "Learning Rate": get("learning_rate"), "Gamma": get("gamma"),
        "Episodes": get("episodes"), "Finite Horizon": get("finite_horizon"),
        "Training Date": get("training_date"), "Avg Wear Margin": get("avg_wear_margin"),
        "Avg Reward": get("avg_reward"), "Avg Violations (Train)": get("avg_violations"),
        "Avg Replacements (Train)": get("avg_replacements"), "Weighted Score": get("weighted_score"),
        "T_ss": get("t_ss"), "Sigma_ss": get("sigma_ss"),
        "Tool Usage %": f"{100 * result['tool_usage_pct']:.1f}%", "Lambda": result["lambda"],
        "Threshold Violations (Eval)": result["threshold_violations"], "T_wt": result["T_wt"],
        "t_FR": result["t_FR"] if result["t_FR"] is not None else "N/A",
    }


# --- SHARED PIECES ---
def page_top(title=None):
    """Page title, with a label that tells this app apart from ARL-V2 in screenshots."""
    left, right = st.columns([5, 1], vertical_alignment="center")
    if title:
        left.title(title)
    # right.badge("V.5.1", icon=":material/history:", color="gray")


def named_results(results):
    """Unique display name per result, numbering repeats."""
    seen, named = {}, {}
    for r in results:
        name = result_name(r)
        seen[name] = seen.get(name, 0) + 1
        named[name if seen[name] == 1 else f"{name} (run {seen[name]})"] = r
    return named


def agent_color(name, chosen):
    """An agent keeps its colour when others are added or removed."""
    taken = {ss.colors[n] for n in chosen if n in ss.colors and n != name}
    if name not in ss.colors or ss.colors[name] in taken:
        ss.colors[name] = next(i for i in range(len(charts.SERIES)) if i not in taken)
    return charts.SERIES[ss.colors[name]]


# --- HOME PAGE ---
def home_page():
    if is_running():
        stop_run()
    t = themes.colors()
    page_top()
    st.html(home.intro(t))
    st.markdown(home.wear_figure(t), unsafe_allow_html=True)
    train, evaluate, _ = st.columns([1, 1, 2])
    if train.button("Train agents", type="primary", width="stretch", icon=":material/play_arrow:"):
        st.switch_page(TRAIN)
    if evaluate.button("Evaluate a saved agent", width="stretch", icon=":material/fact_check:"):
        st.switch_page(EVALUATE)

    st.write("")
    st.header("How AutoRL finds an agent", anchor=False)
    st.markdown("Choosing an algorithm and its settings by hand is slow. AutoRL trains the candidates, "
                "scores them the same way and builds on the best one.")
    st.markdown(home.pipeline_figure(t, ALGORITHMS, list(ATTENTION.values())), unsafe_allow_html=True)

    st.write("")
    st.header("How an agent learns", anchor=False)
    st.markdown("Each agent replays a recorded tool run. At every step it reads the sensors and makes one choice.")
    loop, rewards = st.columns(2, gap="large", vertical_alignment="center")
    loop.markdown(home.loop_figure(t), unsafe_allow_html=True)
    rewards.html(home.reward_table(t, rl_pdm.R1, rl_pdm.R2, rl_pdm.R3, rl_pdm.R4))


# --- TRAIN PAGE ---
def train_sidebar():
    running = is_running()
    with st.sidebar:
        st.subheader("Training data")
        dataset = data_picker("train_data", disabled=running)

        st.subheader("Agents")
        st.segmented_control("Pipeline", list(PIPELINES), format_func=PIPELINES.get, key="pipeline",
                             disabled=running)
        pipeline = ss.pipeline
        if pipeline:
            st.caption(PIPELINE_HELP[pipeline])
        st.pills("Algorithms", ALGORITHMS, selection_mode="multi", key="algorithms", disabled=running)
        if pipeline != "base":
            st.pills("Attention mechanisms", list(ATTENTION), format_func=ATTENTION.get,
                     selection_mode="multi", key="attention", disabled=running)

        st.subheader("Hyperparameters")
        st.number_input("Timesteps per agent", min_value=100, step=10_000, key="timesteps", disabled=running,
                        help="One timestep is one sensor reading and one decision. PPO and REINFORCE learn after "
                             "every 2,048 timesteps.")
        st.text_input("Learning rate α", key="lr_text", disabled=running,
                      help="Separate several values with commas to train one agent for each.")
        lrs, lr_error = parse_numbers(ss.lr_text, 0, 1, high_ok=False)
        if lr_error:
            st.error(lr_error)
        st.text_input("Discount factor γ", key="gamma_text", disabled=running,
                      help="Separate several values with commas to train one agent for each.")
        gammas, gamma_error = parse_numbers(ss.gamma_text, 0, 1, high_ok=True)
        if gamma_error:
            st.error(gamma_error)
        st.pills("Network activation function", ["ReLU", "Tanh"], selection_mode="single", default="ReLU",
                 key="activation", disabled=running)
        # st.checkbox("Include tool age as an input", key="use_age", disabled=running,
                    # help="Gives the agent the number of steps since the tool was fitted, beside the sensors. "
                        #  "Off means sensors alone.")
        st.number_input("Wear threshold for evaluation", min_value=1, step=1, key="threshold", disabled=running,
                        help="Tool wear threshold for maintenance decisions.")

        blockers = []
        if not dataset:
            blockers.append("choose training data")
        elif data_problem(dataset):
            blockers.append("fix the data file")
        if not pipeline:
            blockers.append("choose a pipeline")
        if not ss.algorithms:
            blockers.append("pick an algorithm")
        if pipeline != "base" and not ss.attention:
            blockers.append("pick an attention mechanism")
        if lr_error or gamma_error:
            blockers.append("correct the hyperparameters")

        base = len(ss.algorithms or []) * len(lrs) * len(gammas)
        extra = len(ss.attention or [])
        count = {"autorl": base + extra, "base": base, "attention": base * extra}.get(pipeline, 0)
        st.button(f"Train {count} agent{'s' if count != 1 else ''}" if not blockers else "Train agents",
                  type="primary", width="stretch", icon=":material/play_arrow:",
                  disabled=running or bool(blockers), on_click=start_run, args=(lrs, gammas))
        if blockers and not running:
            st.caption("To start: " + ", ".join(blockers) + ".")
    return dataset


def data_overview(dataset):
    data = load_data(dataset)
    schema, wear = schema_of(data.columns), data["tool_wear"]
    over = np.where(wear > ss.threshold)[0]
    st.subheader(f"Training data: {dataset['name']}")
    cols = st.columns(4)
    cols[0].metric("Machine data", schema if schema != "UNKNOWN" else "Other", border=True,
                   help="Detected from the column names.")
    cols[1].metric("Steps", f"{len(data):,}", border=True)
    cols[2].metric("Tool wear", f"{wear.iloc[0]:.0f} to {wear.max():.0f}", border=True)
    cols[3].metric("Passes the threshold", f"step {over[0]}" if len(over) else "never", border=True)
    st.plotly_chart(charts.wear_curve(data, ss.threshold), theme=None, key="train_wear")
    with st.expander("Sensor channels"):
        st.plotly_chart(charts.sensor_grid(data, sensor_columns(data)), theme=None, key="train_sensors")


def run_summary():
    """What the last run did, once it is no longer running."""
    run = ss.run
    finished = sum(t["status"] in ("Done", "Failed") for t in run["tasks"])
    recent = ss.results[run["first_result"]:]
    good = good_results(recent)
    if run["state"] == "stopped":
        text, button = st.columns([5, 1], vertical_alignment="center")
        text.info(f"Training stopped after {finished} of {len(run['tasks'])} agents. "
                  "Finished agents are kept.", icon=":material/pause_circle:")
        button.button("Resume", on_click=resume_run, width="stretch", icon=":material/play_arrow:")
    elif good:
        best = max(good, key=lambda r: r["Weighted Score"])
        st.success(f"Trained {len(good)} agent{'s' if len(good) != 1 else ''} on {run['data']['name']}. "
                   f"Best score: **{result_name(best)}** at {best['Weighted Score']:.3f}.",
                   icon=":material/check_circle:")
    if good:
        st.page_link(COMPARE, label="Compare agents", icon=":material/compare_arrows:")
    if run["best"]:
        st.caption(f"Attention was added to the best base agent: {run['best']}.")
    show_queue(st, run["tasks"])
    for r in recent:
        if "error" in r:
            with st.expander(f"{result_name(r)} failed: {r['error'][:90]}"):
                st.code(r.get("traceback", r["error"]))


def train_page():
    dataset = train_sidebar()
    page_top("Train agents")
    if is_running():
        execute_run()
        return
    if ss.run:
        run_summary()
        st.divider()
    problem = data_problem(dataset) if dataset else None
    if problem:
        st.error(problem)
    elif dataset:
        data_overview(dataset)
    else:
        st.markdown(
            "Train reinforcement learning agents that decide when to replace a cutting tool, "
            "using only sensor readings.\n\n"
            "1. Choose a CSV of sensor data in the sidebar.\n"
            "2. Pick algorithms and attention mechanisms, then start training.\n"
            "3. Compare the agents, then evaluate one on a test file.")


# --- COMPARE PAGE ---
def results_table(named):
    table = pd.DataFrame([{
        "Agent": r["Label"], "α": f"{r['LR']:g}", "γ": f"{r['Gamma']:g}",
        "Avg wear margin": r["Avg Wear Margin"], "Avg reward": r["Avg Reward"],
        "Avg violations": r["Avg Violations"], "Avg replacements": r["Avg Replacements"],
        "T_ss": r["T_ss"], "Sigma_ss": r["Sigma_ss"], "Weighted score": r["Weighted Score"],
        "Timesteps": r["Timesteps"], "Updates": r["Updates"],
    } for r in named.values()])
    t = themes.colors()
    mark = f"background-color: {t['tint']}; color: {t['ink']}"
    # The same columns that the original app highlighted.
    style = table.style.highlight_max(subset=["Avg reward", "Weighted score"], props=mark).highlight_min(
        subset=["Avg violations", "Avg replacements", "Avg wear margin", "T_ss", "Sigma_ss"], props=mark)
    st.dataframe(style, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.3f")
        for c in table.columns if c not in ("Agent", "α", "γ", "Timesteps", "Updates")})


def compare_page():
    if is_running():
        stop_run()
    page_top("Compare agents")
    good = good_results()
    if ss.run and ss.run["state"] == "stopped":
        st.info("Training is paused. Resume it from the Train page.", icon=":material/pause_circle:")
    if not good:
        st.markdown("Agents trained in this session appear here with their scores and learning curves.")
        st.page_link(TRAIN, label="Train agents", icon=":material/play_arrow:")
        return

    named = named_results(good)
    results_table(named)
    st.caption("Shaded cells are the best value in their column.")
    save_buttons(training_rows(good), TRAINING_XLSX, "autorl_v1_training_results.csv", "training", id_column="ID")

    score = lambda n: named[n]["Weighted Score"]  # noqa: E731
    best_base = max((n for n, r in named.items() if not r["Attention"]), key=score, default=None)
    best_attention = max((n for n, r in named.items() if r["Attention"]), key=score, default=None)
    if best_base and best_attention:
        st.subheader("Best agent comparison")
        left, right = st.columns(2)
        left.metric("Best base agent", f"{score(best_base):.3f}", border=True)
        left.caption(best_base)
        right.metric("Best attention agent", f"{score(best_attention):.3f}",
                     delta=f"{score(best_attention) - score(best_base):+.3f} against base", border=True)
        right.caption(best_attention)

    st.subheader("Learning curves")
    # A new key per result set resets the selection to the current best pair.
    chosen = st.multiselect("Agents to plot", list(named), default=[n for n in (best_base, best_attention) if n],
                            max_selections=len(charts.SERIES), key=f"compare_{len(ss.results)}_{good[0]['model_filename']}")
    if chosen:
        st.plotly_chart(charts.training_curves([{
            "name": n, "color": agent_color(n, chosen), "metrics": named[n]["full_metrics"],
            "t_ss": named[n]["T_ss"], "sigma_ss": named[n]["Sigma_ss"]} for n in chosen], height=640),
            theme=None, key="compare_curves")
        st.caption("Bold lines are rolling averages over 10% of the episodes. The dashed lines in the reward plot mark "
                   "each agent's first learning update.")


# --- EVALUATE PAGE ---
def run_evaluation(model_name, model_path, dataset):
    try:
        result = rl_pdm.evaluate_trained_model(model_path, dataset["path"],
                                               wear_threshold=float(ss.threshold), seed=42)
    except Exception as e:
        result = {"error": True, "message": str(e)}
    if result.get("error"):
        ss.evaluation = None
        st.error(f"{model_name} could not be evaluated: {result.get('message')}")
        return
    ss.evaluation = {"model": model_name, "data": dataset["name"], "result": result}


def evaluate_sidebar():
    """Returns the chosen agent and data when a new evaluation was requested."""
    with st.sidebar:
        st.subheader("Agent")
        folders = model_folders()
        if not folders:
            st.caption("No saved agents yet. Train one first.")
            return None
        folder = st.selectbox("Folder", list(folders), key="model_folder")
        names = sorted(rl_pdm.get_available_models(folders[folder]), reverse=True,
                       key=lambda n: os.path.getmtime(os.path.join(folders[folder], n + ".zip")))
        name = st.selectbox("Saved agent, newest first", names, key="model_name")
        path = os.path.join(folders[folder], name)
        meta = rl_pdm.load_model_metadata(path)
        schema = schema_of_model(name, meta)

        # $$$ Side bar pre-trained agent info
        if meta:
            attention = meta.get("attention_mechanism")
            st.caption(f"{meta.get('algorithm')} with "
                       f"{ATTENTION.get(attention, attention) + ' attention' if attention else 'no attention'}, "
                       f"trained on {meta.get('training_data')} for "
                       + (f"{meta['timesteps']:,} timesteps." if meta.get("timesteps") else f"{1000*meta.get('episodes'):.1E} timesteps.")
                       + (" Knows the tool's age." if meta.get("uses_tool_age") else ""))

        st.subheader("Test data")
        dataset = data_picker("eval_data", schema=schema)
        problem = data_problem(dataset) if dataset else None
        if dataset and not problem and not fits_schema(load_data(dataset), schema):
            problem = f"{dataset['name']} has different sensors. This agent was trained on {schema} sensors."
        if problem:
            st.error(problem)
        st.number_input("Wear threshold for evaluation", min_value=1, step=1, key="threshold")
        if st.button("Evaluate agent", type="primary", width="stretch", icon=":material/fact_check:",
                     disabled=not dataset or bool(problem)):
            return name, path, dataset
    return None


def show_evaluation(evaluation):
    result = evaluation["result"]
    st.subheader(f"{evaluation['model']} on {evaluation['data']}")
    cols = st.columns(5)
    cols[0].metric("Tool usage", f"{100 * result['tool_usage_pct']:.1f}%", border=True, help="t_FR / T_wt")
    cols[1].metric("Lambda (λ)", result["lambda"], border=True, help="T_wt - t_FR. Ideal is zero.")
    cols[2].metric("Threshold violations", result["threshold_violations"], border=True,
                   help="Number of timesteps where wear exceeded threshold.")
    cols[3].metric("Passed at (T_wt)", f"step {result['T_wt']}", border=True,
                   help="Timestep where tool wear first crosses the threshold.")
    cols[4].metric("Replaced at (t_FR)", f"step {result['t_FR']}" if result["t_FR"] is not None else "None",
                   border=True, help="Timestep of the first replacement action.")
    st.plotly_chart(charts.evaluation(result), theme=None, key="evaluation_chart")
    save_buttons([evaluation_row(evaluation)], EVALUATION_XLSX, "autorl_v1_evaluation.csv", "evaluation")


def evaluate_page():
    if is_running():
        stop_run()
    request = evaluate_sidebar()
    page_top("Evaluate an agent")
    if request:
        with st.spinner("Evaluating"):
            run_evaluation(*request)
    if ss.evaluation:
        show_evaluation(ss.evaluation)
    elif not request:
        st.markdown("Choose a saved agent and a test file in the sidebar to see when it would replace the tool, "
                    "and how close that is to the wear threshold.")


# --- NAVIGATION ---
HOME = st.Page(home_page, title="Home", icon=":material/home:", default=True)
TRAIN = st.Page(train_page, title="Train", icon=":material/model_training:")
COMPARE = st.Page(compare_page, title="Compare", icon=":material/compare_arrows:")
EVALUATE = st.Page(evaluate_page, title="Evaluate", icon=":material/fact_check:")
st.navigation([HOME, TRAIN, COMPARE, EVALUATE], position="top").run()
if ss.pop("theme_changed", False):
    st.rerun()
