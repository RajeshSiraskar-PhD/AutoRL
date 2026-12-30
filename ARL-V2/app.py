# ---------------------------------------------------------------------------------------
# AutoRL: Auto-train Predictive Maintenance Agents
# Author: Rajesh Siraskar
# Web-UX code
# V.7.1: 30-Dec-2026 Smoke test setting, clearer names
# V.7.0: 30-Dec-2026 Training and evaluation method 2 (rl_core.py), several training tools and seeds
# V.6.1: 30-Dec-2026 Home page, dark and light themes
# V.6.0: 29-Dec-2026 Modernised UI: Train / Compare / Evaluate pages
# V.5.0: 22-Feb-2026 Re-baselined version
# ---------------------------------------------------------------------------------------
"""
Streamlit front end. Pages are functions at the bottom of this file. Figures are in charts.py,
landing page graphics in home.py, colours in themes.py, training and evaluation in rl_core.py.
rl_pdm.py holds the V1 method and the parts that both versions share.
"""
import json
import os
import re
import tempfile
import time
import traceback
import zipfile
from collections import defaultdict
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

import rl_core  # noqa: E402
import rl_pdm  # noqa: E402

st.set_page_config(page_title="AutoRL", page_icon=":material/build_circle:", layout="wide")

# --- THEME ---
if themes.apply(st.session_state.get("theme", themes.active())):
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
    "autorl": "Trains every base agent, picks the best average score, then adds each attention mechanism to that one.",
    "base": "Trains every algorithm without attention.",
    "attention": "Trains every algorithm with every attention mechanism.",
}
SENSOR_COUNT = {"IEEE": 7, "SIT": 8}
# Read-only sample data. The original project folder is one level up from ARL-V2.
DATA_FOLDERS = ["data", "evalaution-data"]
MODEL_FOLDERS = ["models", "Pre-trained-Agents"]
# New file names, because method 2 scores must not be mixed with V1 scores.
TRAINING_XLSX = HERE / "Training_Results_V2.xlsx"
EVALUATION_XLSX = HERE / "Evaluation_Results_V2.xlsx"
MIN_STEPS = 100
REAL_STEPS = 5000  # below this a run only shows that the code works
PRESETS = {
    "Smoke test": {"steps": 100, "seeds": 1, "lr_text": "0.0003"},
    "Short run": {"steps": 10_000, "seeds": 1, "lr_text": "0.0003"},
    "Full training": {"steps": 50_000, "seeds": 5, "lr_text": "0.0001, 0.0003"},
}
METHODS = {rl_core.METHOD: "First signal", 1: "V1 method"}
HAS_EXCEL = find_spec("openpyxl") is not None

DEFAULTS = {
    "pipeline": "autorl",
    "algorithms": ALGORITHMS,
    "attention": list(ATTENTION),
    "steps": 10_000,
    "seeds": 1,
    "lr_text": "0.0003",
    "gamma_text": "0.99",
    "use_age": False,
    "train_threshold": 285,
    "eval_threshold": 300,
    "method": rl_core.METHOD,
    "theme": themes.active(),
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
    # Re-assigning keeps a widget's value while another page is open.
    st.session_state[key] = st.session_state[key]

ss = st.session_state
ss.setdefault("results", [])       # successful and failed training results, in order
ss.setdefault("run", None)         # the training queue, see start_run()
ss.setdefault("train_data", [])    # [{'name', 'path'}, ...]
ss.setdefault("eval_data", None)
ss.setdefault("evaluation", None)  # {'model', 'data', 'result', 'updates', 'schema'}
ss.setdefault("unseen", None)      # results of the trained agents on tools they have not seen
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
    if any(str(c).startswith("Unnamed") for c in data.columns):
        return (f"{dataset['name']} has a column with no name, usually a row index left over from an export. "
                "It would be read as a sensor. Delete that column and load the file again.")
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


def tool_picker(disabled=False):
    """Choose one or more training tools of the same machine type, or upload them."""
    source = st.segmented_control("Data source", ["Project files", "Upload"], default="Project files",
                                  key="train_source", label_visibility="collapsed", disabled=disabled)
    if source == "Upload":
        uploads = st.file_uploader("Sensor data (CSV), one file per tool", type="csv", accept_multiple_files=True,
                                   key="train_upload", disabled=disabled)
        if uploads:
            folder = Path(ss.workdir) / "train_data"
            folder.mkdir(parents=True, exist_ok=True)
            chosen = []
            for upload in uploads:
                stem = re.sub(r"[^\w\-]+", "_", Path(upload.name).stem)
                path = folder / f"{stem}.csv"
                path.write_bytes(upload.getvalue())
                chosen.append({"name": stem, "path": str(path)})
            ss.train_data = chosen
        elif ss.train_data:
            st.caption("Using " + ", ".join(d["name"] for d in ss.train_data))
        return ss.train_data

    tools = {}
    for path in data_library().values():
        tools.setdefault(Path(path).stem, path)  # the same tool can be in both data folders
    ss.setdefault("train_tools", [d["name"] for d in ss.train_data if d["name"] in tools])
    ss.train_tools = [n for n in ss.train_tools if n in tools]
    st.multiselect("Training tools", list(tools), key="train_tools", placeholder="Choose tools", disabled=disabled,
                   help="Agents trained on one tool rarely work on another. Keep some tools out, to test on.")
    ss.train_data = [{"name": n, "path": tools[n]} for n in ss.train_tools]
    return ss.train_data


def training_problem(datasets):
    for dataset in datasets:
        problem = data_problem(dataset)
        if problem:
            return problem
    if len({tuple(sensor_columns(load_data(d))) for d in datasets}) > 1:
        return "The training tools have different sensors. Choose tools from one machine type."
    return None


def unseen_tools(schema, trained_on):
    """Project tools of this machine type that were not used for training."""
    tools = {}
    for path in data_library().values():
        dataset = {"name": Path(path).stem, "path": path}
        if dataset["name"] not in trained_on and dataset["name"] not in tools and not data_problem(dataset):
            if schema_of(load_data(dataset).columns) == schema:
                tools[dataset["name"]] = dataset
    return list(tools.values())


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


@st.cache_data(show_spinner=False)
def model_info(path, mtime):
    """Metadata plus the update counter that Stable-Baselines3 keeps inside the saved file."""
    info = {"meta": {}, "updates": None}
    meta_path = Path(path + "_metadata.json")
    if meta_path.exists():
        try:
            info["meta"] = json.loads(meta_path.read_text())
        except ValueError:
            pass
    try:
        with zipfile.ZipFile(path + ".zip") as z:
            info["updates"] = json.loads(z.read("data")).get("_n_updates")
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        pass
    return info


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
def make_task(algo, lr, gamma, seed, attention=None):
    label = algo + (f" + {ATTENTION[attention]}" if attention else "")
    return {"algo": algo, "lr": lr, "gamma": gamma, "seed": seed, "attention": attention,
            "label": label, "status": "Waiting", "score": None}


def start_run(lrs, gammas):
    """Button callback: snapshot the settings and build the queue."""
    grid = [(a, lr, g, s) for a in ss.algorithms for lr in lrs for g in gammas for s in range(int(ss.seeds))]
    if ss.pipeline == "attention":
        tasks = [make_task(*g, attention=att) for g in grid for att in ss.attention]
    else:
        tasks = [make_task(*g) for g in grid]
    ss.results, ss.colors, ss.unseen = [], {}, None
    ss.run = {
        "state": "running",
        "pipeline": ss.pipeline,
        "data": [dict(d) for d in ss.train_data],
        "steps": int(ss.steps),
        "seeds": int(ss.seeds),
        "use_age": bool(ss.use_age),
        "train_threshold": float(ss.train_threshold),
        "attention": list(ss.attention),
        "tasks": tasks,
        "best": None,
        "times": [],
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


def good_results():
    return [r for r in ss.results if "error" not in r]


def agent_name(result):
    """One name for all seeds of the same settings."""
    return f"{result['label']} (α {result['lr']:g}, γ {result['gamma']:g})"


def by_agent(results):
    groups = defaultdict(list)
    for r in results:
        groups[agent_name(r)].append(r)
    return dict(groups)


def mean_score(results):
    return float(np.mean([r["score"] for r in results]))


def add_attention_phase(run):
    """AutoRL phase 2: attention variants of the base agent with the best average over its seeds."""
    base = by_agent(good_results())
    if run["pipeline"] != "autorl" or run["best"] or not base or not run["attention"]:
        return
    name = max(base, key=lambda n: mean_score(base[n]))
    best, run["best"] = base[name][0], name
    run["tasks"] += [make_task(best["algorithm"], best["lr"], best["gamma"], seed, att)
                     for att in run["attention"] for seed in range(run["seeds"])]


def queue_table(tasks):
    return pd.DataFrame([{
        "Agent": t["label"], "Status": t["status"],
        "Score": "" if t["score"] is None else f"{t['score']:.3f}",
        "α": f"{t['lr']:g}", "γ": f"{t['gamma']:g}", "Seed": str(t["seed"]),
    } for t in tasks])


def show_queue(slot, tasks):
    slot.dataframe(queue_table(tasks), hide_index=True)


def time_left(run, share):
    """Rough time to the end of the queue, from the agents finished so far."""
    if not run["times"]:
        return ""
    waiting = sum(t["status"] == "Waiting" for t in run["tasks"]) + 1 - share
    if run["pipeline"] == "autorl" and not run["best"]:
        waiting += len(run["attention"]) * run["seeds"]
    minutes = waiting * float(np.mean(run["times"])) / 60
    return f", about {minutes:.0f} min left" if minutes >= 1 else ", under a minute left"


def execute_run():
    """Work through the queue. Any click reruns the script, which ends this loop between updates."""
    run = ss.run
    # The previous page state stays on screen, dimmed, until a script ends. Hide it during the run.
    st.html('<style>.stMain [data-stale="true"], '
            '.stMain [data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) { display: none; }</style>')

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

        def on_update(history, task=task, done=done, total=total):
            share = min(1.0, history["steps"][-1] / run["steps"])
            progress.progress(min(1.0, (done + share) / total),
                              text=f"Agent {done + 1} of {total}: {task['label']}, step {min(history['steps'][-1], run['steps']):,} of "
                                   f"{run['steps']:,}{time_left(run, share)}")
            if len(history["steps"]) % 4 == 0:
                chart.plotly_chart(charts.training_curves(
                    [{"name": task["label"], "color": charts.SERIES[0], "histories": [history]}],
                    run["train_threshold"], height=520), theme=None,
                    key=f"live_{len(ss.results)}_{history['steps'][-1]}")

        progress.progress(done / total, text=f"Agent {done + 1} of {total}: {task['label']}, starting")
        title.subheader(f"Training {task['label']}, seed {task['seed']}")
        show_queue(table, run["tasks"])

        started = time.time()
        try:
            result = rl_core.train_agent(
                [d["path"] for d in run["data"]], [d["name"] for d in run["data"]], task["algo"], task["lr"],
                task["gamma"], run["steps"], run["train_threshold"], attention=task["attention"], seed=task["seed"],
                use_age=run["use_age"], report=on_update)
            run["times"].append(time.time() - started)
        except Exception as e:
            result = {"error": str(e), "traceback": traceback.format_exc(), "lr": task["lr"], "gamma": task["gamma"],
                      "seed": task["seed"]}
        result["label"] = task["label"]
        ss.results.append(result)
        task["status"] = "Failed" if "error" in result else "Done"
        task["score"] = result.get("score")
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
        "Date": now, "Algorithm": r["algorithm"], "Attention": r["attention"] or "None", "LR": r["lr"],
        "Gamma": r["gamma"], "Seed": r["seed"], "Steps": r["steps"], "Training tools": r["data"],
        "Knows tool age": r["use_age"], "Training threshold": r["threshold"], "Score": r["score"],
        "Mean wear at replacement": r["mean_wear_at_replacement"], "Tools replaced in time": r["tools_replaced_in_time"],
        "Violations": r["violations"], "Mean reward": r["mean_reward"], "Policy updates": r["updates"],
        "Best checkpoint step": r["best_step"], "Model file name": r["model_filename"],
    } for r in results]


def evaluation_row(evaluation):
    result, meta = evaluation["result"], evaluation["result"]["training_metadata"]
    usage = result["tool_usage_pct"]
    return {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Evaluation method": METHODS[result["method"]],
        "Model file name": evaluation["model"], "Test tool": evaluation["data"],
        "Algorithm": meta.get("algorithm"), "Attention": meta.get("attention_mechanism") or "None",
        "Training tools": meta.get("training_data"), "LR": meta.get("learning_rate"), "Gamma": meta.get("gamma"),
        "Seed": meta.get("seed"), "Policy updates": evaluation["updates"], "Threshold": result["wear_threshold"],
        "Replaced at step": result["t_FR"], "Wear at replacement": result["wear_at_replacement"],
        "Tool usage %": round(100 * usage, 1) if usage is not None else None, "Lambda": result["lambda"],
        "Violation steps": result["threshold_violations"], "Threshold passed at step": result["T_wt"],
    }


# --- SHARED PIECES ---
def page_top(title=None):
    """Page title with the theme menu at the right."""
    left, right = st.columns([5, 1], vertical_alignment="center")
    if title:
        left.title(title)
    # Changing the theme reruns the page, which would restart the agent being trained.
    with right.popover("Theme", icon=":material/palette:", width="stretch", disabled=is_running()):
        st.radio("Theme", list(themes.THEMES), format_func=lambda n: themes.THEMES[n]["label"], key="theme",
                 label_visibility="collapsed")


def untrained_warning(names):
    st.warning(
        f"**Never trained: {', '.join(names)}.** The run ended before the first learning step, so the weights are "
        "still random. The results do not reflect the algorithm.", icon=":material/warning:")


def quality_warnings(groups):
    if any(r["steps"] < REAL_STEPS for rs in groups.values() for r in rs):
        st.info("**Smoke test.** These agents trained for too few steps to learn. The run shows that the code works, "
                "so ignore the scores.", icon=":material/science:")
        return
    untrained = [n for n, rs in groups.items() if min(r["updates"] for r in rs) == 0]
    if untrained:
        untrained_warning(untrained)
    overrun = [n for n, rs in groups.items() if sum(r["violations"] for r in rs) > 0]
    if overrun:
        st.warning(f"**Overran a training tool: {', '.join(overrun)}.** At least one saved agent let a tool pass the "
                   "training threshold.", icon=":material/warning:")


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
def load_preset():
    for key, value in PRESETS.get(ss.preset, {}).items():
        ss[key] = value


def train_sidebar():
    running = is_running()
    with st.sidebar:
        st.subheader("Training data")
        datasets = tool_picker(disabled=running)
        problem = training_problem(datasets) if datasets else None
        if len(datasets) == 1 and not problem:
            st.caption("One tool is enough to try things out. For real results choose three or more.")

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

        st.subheader("Training length")
        st.segmented_control("Load settings", list(PRESETS), key="preset", on_change=load_preset, disabled=running,
                             help="Fills in the steps, seeds and learning rates below. You can still change them.")
        st.caption("Smoke test: does the code run? Short run: a first look. Full training: results to report.")
        st.number_input("Steps per agent", min_value=MIN_STEPS, step=5000, key="steps", disabled=running,
                        help="One step is one sensor reading and one decision. Steps are used instead of episodes "
                             "because an episode can last from 1 step to a whole tool life.")
        st.number_input("Seeds per agent", min_value=1, max_value=20, step=1, key="seeds", disabled=running,
                        help="Trains each agent again from a different random start. Results are averaged, "
                             "so a lucky run does not win.")

        st.subheader("Hyperparameters")
        st.text_input("Learning rate α", key="lr_text", disabled=running,
                      help="Separate several values with commas to train one agent for each.")
        lrs, lr_error = parse_numbers(ss.lr_text, 0, 1, high_ok=False)
        if lr_error:
            st.error(lr_error)
        elif max(lrs) > 0.01:
            st.warning("Learning rates above 0.01 usually stop these agents from learning.", icon=":material/warning:")
        st.text_input("Discount factor γ", key="gamma_text", disabled=running,
                      help="Separate several values with commas to train one agent for each.")
        gammas, gamma_error = parse_numbers(ss.gamma_text, 0, 1, high_ok=True)
        if gamma_error:
            st.error(gamma_error)
        st.number_input("Training wear threshold", min_value=1, step=1, key="train_threshold", disabled=running,
                        help="Set it a little below the real limit (300) as a safety margin.")
        st.checkbox("Include tool age as an input", key="use_age", disabled=running,
                    help="Adds the number of steps since the tool was fitted to the sensor readings. "
                         "Off means the agent uses sensors alone.")

        blockers = []
        if not datasets:
            blockers.append("choose training tools")
        elif problem:
            blockers.append("fix the training data")
        if not pipeline:
            blockers.append("choose a pipeline")
        if not ss.algorithms:
            blockers.append("pick an algorithm")
        if pipeline != "base" and not ss.attention:
            blockers.append("pick an attention mechanism")
        if lr_error or gamma_error:
            blockers.append("correct the hyperparameters")

        seeds = int(ss.seeds)
        base = len(ss.algorithms or []) * len(lrs) * len(gammas) * seeds
        layers = len(ss.attention or [])
        count = {"autorl": base + layers * seeds, "base": base, "attention": base * layers}.get(pipeline, 0)
        st.button(f"Train {count} agent{'s' if count != 1 else ''}" if not blockers else "Train agents",
                  type="primary", width="stretch", icon=":material/play_arrow:",
                  disabled=running or bool(blockers), on_click=start_run, args=(lrs, gammas))
        if blockers and not running:
            st.caption("To start: " + ", ".join(blockers) + ".")
    return datasets, problem


def data_overview(datasets):
    frames = {d["name"]: load_data(d) for d in datasets}
    first = next(iter(frames.values()))
    schema = schema_of(first.columns)
    names = list(frames)
    st.subheader("Training data: " + ", ".join(names))
    over = [int(np.argmax(f["tool_wear"] > ss.train_threshold)) for f in frames.values()
            if (f["tool_wear"] > ss.train_threshold).any()]
    cols = st.columns(4)
    cols[0].metric("Machine data", schema if schema != "UNKNOWN" else "Other", border=True,
                   help="Detected from the column names.")
    cols[1].metric("Tools", len(frames), border=True)
    cols[2].metric("Steps", f"{sum(len(f) for f in frames.values()):,}", border=True)
    cols[3].metric("Pass the training threshold", f"{len(over)} of {len(frames)}", border=True)
    if len(over) < len(frames):
        st.warning(f"Wear does not pass {ss.train_threshold} in every file, so agents may not learn the limit.",
                   icon=":material/warning:")
    if schema != "UNKNOWN":
        unseen = [d["name"] for d in unseen_tools(schema, names)]
        st.caption("Kept for testing: " + ", ".join(unseen) + "." if unseen
                   else "No tools of this type are left for testing. Remove one from the training tools.")
    st.plotly_chart(charts.wear_curves({n: f["tool_wear"] for n, f in frames.items()}, ss.train_threshold),
                    theme=None, key="train_wear")
    with st.expander(f"Sensor channels of {names[0]}"):
        st.plotly_chart(charts.sensor_grid(first, sensor_columns(first)), theme=None, key="train_sensors")


def run_summary():
    """What the last run did, once it is no longer running."""
    run = ss.run
    finished = sum(t["status"] in ("Done", "Failed") for t in run["tasks"])
    good = good_results()
    groups = by_agent(good)
    if run["state"] == "stopped":
        text, button = st.columns([5, 1], vertical_alignment="center")
        text.info(f"Training stopped after {finished} of {len(run['tasks'])} agents. "
                  "Finished agents are kept.", icon=":material/pause_circle:")
        button.button("Resume", on_click=resume_run, width="stretch", icon=":material/play_arrow:")
    elif good:
        best = max(groups, key=lambda n: mean_score(groups[n]))
        st.success(f"Trained {len(good)} agent{'s' if len(good) != 1 else ''}. Best on the training tools: "
                   f"**{best}** at {mean_score(groups[best]):.3f}. Evaluate them on unseen test data on the Compare page.",
                   icon=":material/check_circle:")
    if good:
        quality_warnings(groups)
        st.page_link(COMPARE, label="Compare agents", icon=":material/compare_arrows:")
    if run["best"]:
        st.caption(f"Attention was added to the best base agent: {run['best']}.")
    show_queue(st, run["tasks"])
    for r in ss.results:
        if "error" in r:
            with st.expander(f"{agent_name(r)}, seed {r['seed']} failed: {r['error'][:90]}"):
                st.code(r["traceback"])


def train_page():
    datasets, problem = train_sidebar()
    page_top("Train agents")
    if is_running():
        execute_run()
        return
    if ss.run:
        run_summary()
        st.divider()
    if problem:
        st.error(problem)
    elif datasets:
        data_overview(datasets)
    else:
        st.markdown(
            "Train reinforcement learning agents that decide when to replace a cutting tool, "
            "using only sensor readings.\n\n"
            "1. Choose three or more tools of one machine type in the sidebar, and leave some out for testing.\n"
            "2. Pick algorithms and attention mechanisms, then start training.\n"
            "3. Compare the agents on unseen test data.")


# --- COMPARE PAGE ---
def results_table(groups):
    table = pd.DataFrame([{
        "Agent": rs[0]["label"], "α": f"{rs[0]['lr']:g}", "γ": f"{rs[0]['gamma']:g}", "Seeds": len(rs),
        "Score": mean_score(rs), "Spread": float(np.std([r["score"] for r in rs])),
        "Wear at replacement": np.mean([r["mean_wear_at_replacement"] for r in rs
                                        if r["mean_wear_at_replacement"] is not None] or [np.nan]),
        "In time": 100 * sum(r["tools_replaced_in_time"] for r in rs) / sum(r["tools"] for r in rs),
        "Updates": min(r["updates"] for r in rs),
        "Best saved agent": max(rs, key=lambda r: r["score"])["model_filename"],
    } for rs in groups.values()]).sort_values("Score", ascending=False)
    t = themes.colors()
    mark = f"background-color: {t['tint']}; color: {t['ink']}"
    style = table.style.highlight_max(subset=["Score", "In time"], props=mark) if len(table) > 1 else table.style
    st.dataframe(style, hide_index=True, column_config={
        "Score": st.column_config.NumberColumn(format="%.3f", help="0 to 1, higher is better: wear margin (40%), "
                                               "reward (30%), no violation and a replacement in time (30%)."),
        "Spread": st.column_config.NumberColumn(format="%.3f", help="Standard deviation of the score between seeds."),
        "Wear at replacement": st.column_config.NumberColumn(format="%.0f"),
        "In time": st.column_config.NumberColumn(format="%.0f%%", help="Training tools replaced before the threshold."),
        "Updates": st.column_config.NumberColumn(format="%d", help="Learning updates performed. 0 means it never learned."),
    })


def test_unseen(groups, tools, threshold):
    """Run every trained agent, and the rules without learning, on every unseen tool."""
    rewards = rl_core.reward_rules()
    rows = []

    def add(name, tool, wear, judged):
        first, late = judged["t_FR"], judged["threshold_violations"] > 0
        crossing = judged["T_wt"] if judged["T_wt"] < len(wear) else None
        reward = rl_core.outcome_reward(first, wear, threshold, rewards)
        rows.append({"Agent": name, "Tool": tool, "Wear at replacement": judged["wear_at_replacement"],
                     "Overran": late, "In window": not late and first is not None
                     and wear[first] >= rl_core.TARGET * threshold,
                     "Score": rl_core.run_score(first, crossing, late, reward, wear, threshold, rewards)})

    for number, (name, results) in enumerate(groups.items()):
        for result in results:
            model, meta = rl_core.load_agent(result["model_path"])
            for tool in tools:
                wear = load_data(tool)["tool_wear"].to_numpy(dtype=float)
                add(name, tool["name"], wear, rl_core.judge(rl_core.agent_output(model, tool["path"]), wear, threshold))
        if number == 0:
            for tool in tools:
                wear = load_data(tool)["tool_wear"].to_numpy(dtype=float)
                for rule, judged in rl_core.baselines(wear, threshold, rl_core.schedule_from(meta, threshold)).items():
                    add(rule, tool["name"], wear, judged)
    return pd.DataFrame(rows)


def unseen_section(groups):
    st.subheader("Results on unseen test data")
    first = good_results()[0]
    trained_on = first["data"].split("+")
    schema = schema_of(load_data(ss.run["data"][0]).columns)
    tools = unseen_tools(schema, trained_on)
    if not tools:
        st.markdown("There are no other tools of this machine type to test on. Train with fewer tools to keep some out.")
        return
    threshold = float(ss.eval_threshold)
    st.markdown(f"This is the result that matters: each agent on tools it was not trained on "
                f"({', '.join(t['name'] for t in tools)}), with a wear threshold of {threshold:g}.")
    if st.button("Evaluate on unseen test data", type="primary", icon=":material/fact_check:"):
        with st.spinner("Testing"):
            ss.unseen = {"rows": test_unseen(groups, tools, threshold), "agents": len(good_results()),
                         "threshold": threshold}
    if not ss.unseen:
        return
    rows, limit = ss.unseen["rows"], ss.unseen["threshold"]
    if ss.unseen["agents"] != len(good_results()):
        st.caption("More agents have been trained since this test. Run it again to include them.")
    table = rows.groupby("Agent").agg(
        Score=("Score", "mean"), Wear=("Wear at replacement", "mean"), Window=("In window", "mean"),
        Overran=("Overran", "mean"), Runs=("Score", "size")).sort_values("Score", ascending=False).reset_index()
    table["Window"] *= 100
    table["Overran"] *= 100
    st.dataframe(table, hide_index=True, column_config={
        "Agent": "Agent or rule", "Score": st.column_config.NumberColumn(format="%.3f"),
        "Wear": st.column_config.NumberColumn("Mean wear at replacement", format="%.0f"),
        "Window": st.column_config.NumberColumn("In the ideal window", format="%.0f%%",
                                                help=f"Replaced between {rl_core.TARGET * limit:.0f} and {limit:g}."),
        "Overran": st.column_config.NumberColumn("Overran the tool", format="%.0f%%"),
        "Runs": st.column_config.NumberColumn("Tool runs", help="Unseen test tools times seeds."),
    })
    schedule = table[table["Agent"].str.startswith(rl_core.PREVENTIVE)]
    agents = table[table["Agent"].isin(groups)]
    if len(schedule) and len(agents):
        best, rule = agents.iloc[0], schedule.iloc[0]
        if best["Score"] <= rule["Score"]:
            st.info(f"**No agent beats preventive maintenance yet.** It scores {rule['Score']:.3f}, the best agent "
                    f"{best['Score']:.3f}. A fixed schedule works well when every tool wears at a similar rate.",
                    icon=":material/info:")
        else:
            st.success(f"**{best['Agent']} beats preventive maintenance**, {best['Score']:.3f} against "
                       f"{rule['Score']:.3f}.", icon=":material/check_circle:")
    shown = [n for n in table["Agent"] if n in groups][:4] + list(schedule["Agent"])
    st.plotly_chart(charts.unseen_tools(rows[rows["Agent"].isin(shown)], shown, limit, rl_core.TARGET * limit),
                    theme=None, key="unseen_chart")
    st.download_button("Download every tool run (CSV)", rows.to_csv(index=False), file_name="autorl_unseen_tools.csv",
                       mime="text/csv", icon=":material/download:")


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

    groups = by_agent(good)
    unseen_section(groups)

    st.subheader("Scores on the training tools")
    results_table(groups)
    quality_warnings(groups)
    save_buttons(training_rows(good), TRAINING_XLSX, "autorl_training_results.csv", "training", id_column="ID")

    best_base = max((n for n, rs in groups.items() if not rs[0]["attention"]), key=lambda n: mean_score(groups[n]),
                    default=None)
    best_attention = max((n for n, rs in groups.items() if rs[0]["attention"]), key=lambda n: mean_score(groups[n]),
                         default=None)
    st.subheader("Learning curves")
    # A new key per result set resets the selection to the current best pair.
    chosen = st.multiselect("Agents to plot", list(groups), default=[n for n in (best_base, best_attention) if n],
                            max_selections=len(charts.SERIES), key=f"compare_{len(ss.results)}_{good[0]['model_filename']}")
    if chosen:
        st.plotly_chart(charts.training_curves([{
            "name": n, "color": agent_color(n, chosen), "histories": [r["history"] for r in groups[n]]}
            for n in chosen], good[0]["threshold"], height=640), theme=None, key="compare_curves")
        st.caption("At regular intervals each agent runs every training tool from new. Bold lines are averages over "
                   "seeds, thin lines are single seeds.")


# --- EVALUATE PAGE ---
def run_evaluation(model_name, model_path, updates, dataset):
    try:
        result = rl_core.evaluate_agent(model_path, dataset["path"], float(ss.eval_threshold), ss.method)
    except Exception as e:
        ss.evaluation = None
        st.error(f"{model_name} could not be evaluated: {e}")
        return
    ss.evaluation = {"model": model_name, "data": dataset["name"], "result": result, "updates": updates}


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
        info = model_info(path, os.path.getmtime(path + ".zip"))
        meta, schema = info["meta"], schema_of_model(name, info["meta"])
        tools = str(meta.get("training_data", "")).split("+")
        if meta:
            attention = meta.get("attention_mechanism")
            length = f"{meta['steps']:,} steps" if meta.get("steps") else f"{meta.get('episodes')} episodes"
            st.caption(f"{meta.get('algorithm')} with "
                       f"{ATTENTION.get(attention, attention) + ' attention' if attention else 'no attention'}, "
                       f"trained on {', '.join(tools)} for {length}"
                       f"{', knows the tool age' if meta.get('uses_tool_age') else ''}.")
        else:
            st.caption("No metadata file beside this agent, so its training data is unknown.")

        st.subheader("Test data")
        dataset = data_picker("eval_data", schema=schema)
        problem = data_problem(dataset) if dataset else None
        if dataset and not problem:
            data = load_data(dataset)
            found = schema_of(data.columns)
            if not fits_schema(data, schema):
                problem = (f"{dataset['name']} has {found + ' sensors' if found != 'UNKNOWN' else 'other sensors'}, "
                           f"but this agent was trained on {schema} sensors.")
            elif schema in SENSOR_COUNT and found == "UNKNOWN":
                st.caption(f"Column names differ from the {schema} layout. Sensors are matched by position: "
                           + ", ".join(sensor_columns(data)) + ".")
            elif dataset["name"] in tools:
                st.caption("This agent was trained on this tool, so it is not unseen test data.")
        if problem:
            st.error(problem)
        st.number_input("Wear threshold", min_value=1, step=1, key="eval_threshold")
        st.radio("Evaluation method", list(METHODS), format_func=METHODS.get, key="method", horizontal=True,
                 help="First signal acts on the agent's first replace decision. The V1 method ignored "
                      "every signal below 95% of the threshold. It is kept to show the difference.")
        if st.button("Evaluate agent", type="primary", width="stretch", icon=":material/fact_check:",
                     disabled=not dataset or bool(problem)):
            return name, path, info["updates"], dataset
    return None


def verdict(result):
    """One sentence that says whether the replacement was good."""
    first, crossing, end = result["t_FR"], result["T_wt"], len(result["timesteps"])
    threshold, wear = result["wear_threshold"], result["wear_at_replacement"]
    crosses = crossing < end
    if first is None:
        if crosses:
            st.error(f"**Never replaced.** Wear passed {threshold:g} at step {crossing} and the tool ran "
                     f"{end - crossing} more steps to the end of the file.", icon=":material/dangerous:")
        else:
            st.info(f"**Never replaced.** Wear never passed {threshold:g} in this file.", icon=":material/info:")
    elif result["threshold_violations"]:
        st.error(f"**Replaced too late.** Step {first} is {first - crossing} steps after wear passed "
                 f"{threshold:g}.", icon=":material/dangerous:")
    elif wear >= rl_core.TARGET * threshold:
        st.success(f"**Well timed.** Replaced at step {first} with wear {wear:.0f}, "
                   f"{100 * wear / threshold:.0f}% of the threshold.", icon=":material/check_circle:")
    else:
        st.warning(f"**Replaced early.** Step {first}, with wear {wear:.0f}. "
                   f"{100 - 100 * wear / threshold:.0f}% of the tool's life was not used.", icon=":material/schedule:")


def baseline_table(evaluation):
    result = evaluation["result"]
    rows = {"This agent": result, **result["baselines"]}
    table = pd.DataFrame([{
        "Agent or rule": name, "Replaced at step": r["t_FR"], "Wear at replacement": r["wear_at_replacement"],
        "Tool usage": 100 * r["tool_usage_pct"] if r["tool_usage_pct"] is not None else None,
        "Violation steps": r["threshold_violations"]} for name, r in rows.items()])
    st.dataframe(table, hide_index=True, column_config={
        "Wear at replacement": st.column_config.NumberColumn(format="%.0f"),
        "Tool usage": st.column_config.NumberColumn(format="%.1f%%")})


def show_evaluation(evaluation):
    result = evaluation["result"]
    first, crossing, end = result["t_FR"], result["T_wt"], len(result["timesteps"])
    st.subheader(f"{evaluation['model']} on {evaluation['data']}")
    if result["method"] == 1:
        ignored = sum(a == 0 for a in result["raw_actions"][:first])
        st.warning(f"**V1 method.** It ignored {ignored} replace signals below 95% of the threshold, so these numbers "
                   "do not show the agent's own timing. In the table below, rules without any learning score the same way.",
                   icon=":material/warning:")
    else:
        verdict(result)
    if evaluation["updates"] == 0:
        untrained_warning([evaluation["model"]])

    cols = st.columns(5)
    cols[0].metric("Tool usage", f"{100 * result['tool_usage_pct']:.1f}%" if first is not None else "n/a", border=True,
                   help="Wear at replacement, as a share of the threshold.")
    cols[1].metric("Replaced at (t_FR)", f"step {first}" if first is not None else "never", border=True)
    cols[2].metric("Threshold passed (T_wt)", f"step {crossing}" if crossing < end else "never", border=True)
    cols[3].metric("Lambda (λ)", result["lambda"] if result["lambda"] is not None else "n/a", border=True,
                   help="Step where wear enters the replacement window, minus the replacement step. "
                        "Closest to zero is best.")
    cols[4].metric("Violation steps", result["threshold_violations"], border=True,
                   help="Steps run above the threshold before a replacement.")
    st.plotly_chart(charts.evaluation(result), theme=None, key="evaluation_chart")
    st.subheader("Compared with rules that do not learn")
    baseline_table(evaluation)
    st.caption("Preventive maintenance replaces after a set number of steps, learned from the agent's training tools."
               if any(n.startswith(rl_core.PREVENTIVE) for n in result["baselines"])
               else "Preventive maintenance is shown for agents trained with this version.")
    save_buttons([evaluation_row(evaluation)], EVALUATION_XLSX, "autorl_evaluation.csv", "evaluation")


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
