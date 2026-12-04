
import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

APP_START_TIME = time.perf_counter()


# ==========================================================
# 1. FILE PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

CLOUDSIM_PATH = os.path.join(
    DATA_DIR, "week8_cloudsim_simulation_results.csv"
)

OPTIMIZED_PATH = os.path.join(
    DATA_DIR, "final_combined_results.csv"
)

TEST_FEATURES_PATH = os.path.join(
    DATA_DIR, "test_features_for_dashboard.csv"
)

CPU_MODEL_PATH = os.path.join(
    MODEL_DIR, "cpu_model.pkl"
)

MEMORY_MODEL_PATH = os.path.join(
    MODEL_DIR, "memory_model.pkl"
)

FEATURE_PATH = os.path.join(
    MODEL_DIR, "model_features.json"
)


# ==========================================================
# 2. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Intelligent Cloud Resource Allocation",
    page_icon="☁️",
    layout="wide"
)

st.title("Intelligent Cloud Resource Allocation")

st.caption(
    "Machine Learning Based Predictive Scaling Dashboard"
)

st.info(
    "End-to-end validation of XGBoost workload prediction, "
    "resource scaling decisions, optimization results and CloudSim policies."
)


# ==========================================================
# 3. LOAD PROJECT DATA
# ==========================================================

@st.cache_data
def load_data():

    cloudsim_df = pd.read_csv(CLOUDSIM_PATH)

    optimized_df = pd.read_csv(OPTIMIZED_PATH)

    test_features_df = pd.read_csv(TEST_FEATURES_PATH)

    return cloudsim_df, optimized_df, test_features_df


if not os.path.exists(CLOUDSIM_PATH):

    st.error(
        f"CloudSim file not found: {CLOUDSIM_PATH}"
    )

    st.stop()


if not os.path.exists(OPTIMIZED_PATH):

    st.error(
        f"Optimized file not found: {OPTIMIZED_PATH}"
    )

    st.stop()


if not os.path.exists(TEST_FEATURES_PATH):

    st.error(
        f"Test feature CSV not found: {TEST_FEATURES_PATH}. "
        "Upload test_features_for_dashboard.csv into the data/ folder."
    )

    st.stop()


try:

    cloudsim_df, optimized_df, test_features_df = load_data()

except Exception as e:

    st.error(f"Error loading project data: {e}")

    st.stop()


# ==========================================================
# 4. LOAD TRAINED XGBOOST MODELS
# ==========================================================

@st.cache_resource
def load_ml_models():

    cpu_model = joblib.load(CPU_MODEL_PATH)

    memory_model = joblib.load(MEMORY_MODEL_PATH)

    with open(FEATURE_PATH, "r") as f:

        feature_info = json.load(f)

    cpu_features = feature_info["cpu_features"]

    memory_features = feature_info["memory_features"]

    return (
        cpu_model,
        memory_model,
        cpu_features,
        memory_features
    )


model_files = [
    CPU_MODEL_PATH,
    MEMORY_MODEL_PATH,
    FEATURE_PATH
]

missing_model_files = [
    path for path in model_files
    if not os.path.exists(path)
]


if missing_model_files:

    st.error(
        "Some trained model files are missing from models/."
    )

    st.write(missing_model_files)

    st.stop()


try:

    (
        cpu_model,
        memory_model,
        cpu_features,
        memory_features
    ) = load_ml_models()

    models_loaded = True

except Exception as e:

    st.error(f"Error loading XGBoost models: {e}")

    st.stop()


# ==========================================================
# 5. BOOLEAN CONVERSION
# ==========================================================

def convert_boolean(series):
    """Convert common CSV boolean representations without hiding invalid values."""
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map({
        "true": True, "false": False,
        "1": True, "0": False,
        "yes": True, "no": False
    })
    invalid = mapped.isna()
    if invalid.any():
        examples = normalized[invalid].drop_duplicates().head(5).tolist()
        raise ValueError(
            f"Unrecognized boolean values in column '{series.name}': {examples}"
        )
    return mapped.astype(bool)


for col in [
    "cpu_sla_violation",
    "memory_sla_violation",
    "cloudlet_finished",
    "vm_created"
]:

    if col in cloudsim_df.columns:
        try:
            cloudsim_df[col] = convert_boolean(cloudsim_df[col])
        except ValueError as e:
            st.error(str(e))
            st.stop()


# ==========================================================
# 6. DATA VALIDATION AND INTERVAL ALIGNMENT
# ==========================================================

cloudsim_required = [
    "interval", "policy", "allocated_cpu_cores", "allocated_memory_gb",
    "actual_cpu_cores", "actual_memory_gb", "cpu_sla_violation",
    "memory_sla_violation"
]

optimized_required = [
    "interval", "actual_required_cpu", "optimized_cpu_allocation",
    "actual_required_memory", "optimized_memory_allocation",
    "cpu_wastage", "memory_wastage"
]

missing_cloudsim = [c for c in cloudsim_required if c not in cloudsim_df.columns]
missing_optimized = [c for c in optimized_required if c not in optimized_df.columns]

if missing_cloudsim or missing_optimized:
    st.error("Required columns are missing from one or more project files.")
    st.write("CloudSim missing columns:", missing_cloudsim)
    st.write("Optimized results missing columns:", missing_optimized)
    st.stop()

# Validate numeric result fields before calculations and plotting.
cloudsim_numeric_columns = [
    "allocated_cpu_cores", "allocated_memory_gb",
    "actual_cpu_cores", "actual_memory_gb"
]
optimized_numeric_columns = [
    "actual_required_cpu", "optimized_cpu_allocation",
    "actual_required_memory", "optimized_memory_allocation",
    "cpu_wastage", "memory_wastage"
]
for frame_name, frame, columns in [
    ("CloudSim", cloudsim_df, cloudsim_numeric_columns),
    ("optimized results", optimized_df, optimized_numeric_columns)
]:
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            st.error(
                f"{frame_name} column '{column}' contains missing or non-numeric values. "
                "Fix the exported CSV before using the dashboard."
            )
            st.stop()

# Validate SLA fields rather than silently treating unknown values as False.
for column in ["cpu_sla_violation", "memory_sla_violation"]:
    if cloudsim_df[column].isna().any():
        st.error(f"CloudSim column '{column}' contains missing values.")
        st.stop()

# Convert interval IDs consistently. This avoids false mismatches such as
# integer 12 versus string "12", while still detecting genuinely different IDs.
for frame_name, frame in [
    ("CloudSim", cloudsim_df),
    ("optimized results", optimized_df),
    ("test features", test_features_df)
]:
    if "interval" not in frame.columns:
        st.error(f"The {frame_name} file does not contain an 'interval' column.")
        st.stop()
    frame["interval"] = pd.to_numeric(frame["interval"], errors="coerce")
    if frame["interval"].isna().any():
        st.error(f"The {frame_name} file contains missing or non-numeric interval IDs.")
        st.stop()

cloudsim_df = cloudsim_df.sort_values(["interval", "policy"]).reset_index(drop=True)
optimized_df = optimized_df.sort_values("interval").reset_index(drop=True)
test_features_df = test_features_df.sort_values("interval").reset_index(drop=True)

if optimized_df["interval"].duplicated().any():
    duplicates = optimized_df.loc[
        optimized_df["interval"].duplicated(keep=False), "interval"
    ].drop_duplicates().tolist()
    st.error(f"Duplicate interval IDs found in final_combined_results.csv: {duplicates[:10]}")
    st.stop()

if test_features_df["interval"].duplicated().any():
    duplicates = test_features_df.loc[
        test_features_df["interval"].duplicated(keep=False), "interval"
    ].drop_duplicates().tolist()
    st.error(f"Duplicate interval IDs found in test_features_for_dashboard.csv: {duplicates[:10]}")
    st.stop()

if cloudsim_df["policy"].isna().any() or cloudsim_df["policy"].astype(str).str.strip().eq("").any():
    st.error("CloudSim contains an empty policy name.")
    st.stop()

if cloudsim_df.duplicated(["interval", "policy"]).any():
    st.error("CloudSim contains duplicate rows for the same interval and policy.")
    st.stop()

optimized_ids = set(optimized_df["interval"].tolist())
feature_ids = set(test_features_df["interval"].tolist())
missing_from_features = sorted(optimized_ids - feature_ids)
extra_in_features = sorted(feature_ids - optimized_ids)

if missing_from_features or extra_in_features:
    st.error("The test-feature CSV and optimized-results CSV do not cover the same workload intervals.")
    st.write("Intervals missing from test_features_for_dashboard.csv:", missing_from_features[:20])
    st.write("Extra intervals in test_features_for_dashboard.csv:", extra_in_features[:20])
    st.stop()

st.success(
    f"Project data loaded: {len(cloudsim_df):,} CloudSim records, "
    f"{len(optimized_df):,} optimized intervals, "
    f"{len(test_features_df):,} model-input rows."
)


# ==========================================================
# 7. MODEL STATUS AND FEATURE VALIDATION
# ==========================================================

st.sidebar.header("ML Model Status")
st.sidebar.success("CPU XGBoost Model Loaded")
st.sidebar.success("Memory XGBoost Model Loaded")
st.sidebar.write(f"CPU input features: {len(cpu_features)}")
st.sidebar.write(f"Memory input features: {len(memory_features)}")

# The feature count is read from model_features.json; it is not hardcoded to 25.
feature_compatible = (
    isinstance(cpu_features, list)
    and isinstance(memory_features, list)
    and len(cpu_features) > 0
    and cpu_features == memory_features
    and len(cpu_features) == len(set(cpu_features))
)

if not feature_compatible:
    st.error(
        "The CPU and memory models must use the same non-empty, unique "
        "feature list in the same order. Check models/model_features.json."
    )
    st.stop()

missing_features = [feature for feature in cpu_features if feature not in test_features_df.columns]

for model_name, model in [("CPU", cpu_model), ("Memory", memory_model)]:
    expected_count = getattr(model, "n_features_in_", None)
    if expected_count is not None and int(expected_count) != len(cpu_features):
        st.error(
            f"{model_name} model expects {expected_count} features, but "
            f"model_features.json lists {len(cpu_features)}."
        )
        st.stop()


# ==========================================================
# 8. GENERATE XGBOOST PREDICTIONS
# ==========================================================

prediction_df = None
prediction_available = False
prediction_error = None

if missing_features:
    st.warning("XGBoost predictions are unavailable because model input columns are missing.")
    st.write("Missing model features:", missing_features)
    st.info("CloudSim and optimization result tabs remain available.")
else:
    try:
        prediction_df = test_features_df.copy()
        X = prediction_df[cpu_features].apply(pd.to_numeric, errors="coerce")

        invalid_counts = X.isna().sum()
        invalid_counts = invalid_counts[invalid_counts > 0]

        if not invalid_counts.empty:
            st.error("Model input contains missing or non-numeric values.")
            st.dataframe(
                invalid_counts.rename("invalid_rows").reset_index().rename(
                    columns={"index": "feature"}
                ),
                use_container_width=True,
                hide_index=True
            )
        elif not np.isfinite(X.to_numpy(dtype=float)).all():
            st.error("Model input contains infinite values. Correct the source CSV before prediction.")
        else:
            prediction_start_time = time.perf_counter()
            cpu_predictions = np.asarray(cpu_model.predict(X), dtype=float).reshape(-1)
            memory_predictions = np.asarray(memory_model.predict(X), dtype=float).reshape(-1)
            prediction_elapsed_seconds = time.perf_counter() - prediction_start_time

            if len(cpu_predictions) != len(prediction_df) or len(memory_predictions) != len(prediction_df):
                raise ValueError("The number of model predictions does not match the number of input rows.")
            if not np.isfinite(cpu_predictions).all() or not np.isfinite(memory_predictions).all():
                raise ValueError("One or both models returned non-finite predictions.")

            prediction_df["predicted_cpu_util"] = cpu_predictions
            prediction_df["predicted_memory_util"] = memory_predictions
            prediction_available = True
            st.success(
                f"Both XGBoost models generated {len(prediction_df):,} predictions successfully."
            )
    except Exception as e:
        prediction_error = str(e)
        st.error(f"Prediction generation failed: {prediction_error}")

# Compact validation report for project review and troubleshooting.
validation_rows = [
    {"Validation": "Required CloudSim columns", "Result": "PASS", "Details": "All required columns present"},
    {"Validation": "Required optimization columns", "Result": "PASS", "Details": "All required columns present"},
    {"Validation": "Unique workload interval IDs", "Result": "PASS", "Details": f"{len(optimized_df):,} unique optimized intervals"},
    {"Validation": "Feature/optimization interval alignment", "Result": "PASS", "Details": "Same interval IDs in both files"},
    {"Validation": "Non-negative resource allocations", "Result": "PASS", "Details": "No negative CPU or memory allocations"},
    {"Validation": "CPU/memory feature configuration", "Result": "PASS", "Details": f"{len(cpu_features)} matching ordered features"},
    {
        "Validation": "XGBoost predictions",
        "Result": "PASS" if prediction_available else "CHECK",
        "Details": f"{len(prediction_df):,} predictions per model" if prediction_available else (prediction_error or f"Missing features: {missing_features}")
    }
]
allocation_checks = {
    "optimized_cpu_allocation": optimized_df["optimized_cpu_allocation"],
    "optimized_memory_allocation": optimized_df["optimized_memory_allocation"],
    "CloudSim allocated_cpu_cores": cloudsim_df["allocated_cpu_cores"],
    "CloudSim allocated_memory_gb": cloudsim_df["allocated_memory_gb"]
}
negative_allocations = {name: int((values < 0).sum()) for name, values in allocation_checks.items()}
if any(count > 0 for count in negative_allocations.values()):
    st.error(f"Negative resource allocations detected: {negative_allocations}")
    st.stop()

with st.expander("System validation report", expanded=False):
    st.dataframe(pd.DataFrame(validation_rows), use_container_width=True, hide_index=True)


# ==========================================================
# 9. SIDEBAR - INTERACTIVE PREDICTIVE SCALING
# ==========================================================

st.sidebar.divider()

st.sidebar.header("Predictive Scaling Controls")

if prediction_available:

    available_intervals = (
        prediction_df["interval"].tolist()
    )

    selected_interval = st.sidebar.selectbox(
        "Select workload interval",
        available_intervals
    )

    current_cores = st.sidebar.selectbox(
        "Starting CPU allocation for simulation",
        [2, 4, 6, 8, 10, 12, 14, 16],
        index=3,
        help="The sequential allocation simulation starts with this CPU capacity."
    )

    current_memory = st.sidebar.selectbox(
        "Starting memory allocation for simulation (GB)",
        [4, 8, 12, 16, 20, 24, 28, 32],
        index=3,
        help="The sequential allocation simulation starts with this memory capacity."
    )

    st.sidebar.divider()
    st.sidebar.subheader("Decision Tuning")
    st.sidebar.caption(
        "Adjust the thresholds and scaling increments. "
        "The XGBoost predictions remain unchanged; the recommendations "
        "update automatically."
    )

    CPU_THRESHOLD = st.sidebar.slider(
        "CPU scale-up threshold (%)",
        min_value=10,
        max_value=95,
        value=67,
        step=1,
        help="CPU must meet or exceed this value in two consecutive intervals."
    )

    MEMORY_THRESHOLD = st.sidebar.slider(
        "Memory scale-up threshold (%)",
        min_value=10,
        max_value=95,
        value=95,
        step=1,
        help="Memory must meet or exceed this value in two consecutive intervals."
    )

    CPU_SCALE_DOWN_THRESHOLD = st.sidebar.slider(
        "CPU scale-down threshold (%)",
        min_value=5,
        max_value=95,
        value=20,
        step=1,
        help="CPU must remain below this value in two consecutive intervals."
    )

    MEMORY_SCALE_DOWN_THRESHOLD = st.sidebar.slider(
        "Memory scale-down threshold (%)",
        min_value=5,
        max_value=95,
        value=70,
        step=1,
        help="Memory must remain below this value in two consecutive intervals."
    )

    cpu_scale_step = st.sidebar.select_slider(
        "CPU scaling step (cores)",
        options=[1, 2, 4],
        value=2
    )

    memory_scale_step = st.sidebar.select_slider(
        "Memory scaling step (GB)",
        options=[2, 4, 8],
        value=4
    )

    cooldown_intervals = st.sidebar.slider(
        "Cooldown (intervals)",
        min_value=0,
        max_value=10,
        value=2,
        step=1,
        help="After scaling, that resource is prevented from scaling again for this many subsequent intervals."
    )

    if CPU_SCALE_DOWN_THRESHOLD >= CPU_THRESHOLD:
        st.sidebar.error("CPU scale-down threshold must be lower than CPU scale-up threshold.")
        st.stop()

    if MEMORY_SCALE_DOWN_THRESHOLD >= MEMORY_THRESHOLD:
        st.sidebar.error("Memory scale-down threshold must be lower than memory scale-up threshold.")
        st.stop()

else:

    selected_interval = None
    current_cores = 8
    current_memory = 16
    CPU_THRESHOLD = 80
    MEMORY_THRESHOLD = 80
    CPU_SCALE_DOWN_THRESHOLD = 50
    MEMORY_SCALE_DOWN_THRESHOLD = 50
    cpu_scale_step = 2
    memory_scale_step = 4
    cooldown_intervals = 2


# ==========================================================
# 10. PREDICTIVE SCALING DECISION
# ==========================================================

st.header("XGBoost Predictive Scaling")

if prediction_available:

    current_position = prediction_df.index[
        prediction_df["interval"] == selected_interval
    ][0]

    selected_row = prediction_df.iloc[
        current_position
    ]

    predicted_cpu = float(
        selected_row["predicted_cpu_util"]
    )

    predicted_memory = float(
        selected_row["predicted_memory_util"]
    )

    previous_cpu = None

    previous_memory = None

    # Get previous interval predictions

    if current_position > 0:

        previous_row = prediction_df.iloc[
            current_position - 1
        ]

        previous_cpu = float(
            previous_row["predicted_cpu_util"]
        )

        previous_memory = float(
            previous_row["predicted_memory_util"]
        )

    # ------------------------------------------------------
    # SELECTED-INTERVAL DECISION
    # ------------------------------------------------------

    # The selected recommendation starts from the allocation chosen in
    # the sidebar. This makes each demonstration reproducible (e.g. 8 -> 10).
    starting_cpu_allocation = int(current_cores)
    starting_memory_allocation = int(current_memory)

    cpu_high = (
        previous_cpu is not None
        and predicted_cpu >= CPU_THRESHOLD
        and previous_cpu >= CPU_THRESHOLD
    )
    cpu_low = (
        previous_cpu is not None
        and predicted_cpu < CPU_SCALE_DOWN_THRESHOLD
        and previous_cpu < CPU_SCALE_DOWN_THRESHOLD
    )
    memory_high = (
        previous_memory is not None
        and predicted_memory >= MEMORY_THRESHOLD
        and previous_memory >= MEMORY_THRESHOLD
    )
    memory_low = (
        previous_memory is not None
        and predicted_memory < MEMORY_SCALE_DOWN_THRESHOLD
        and previous_memory < MEMORY_SCALE_DOWN_THRESHOLD
    )

    if cpu_high:
        recommended_cores = min(current_cores + cpu_scale_step, 16)
        cpu_action = "SCALE UP" if recommended_cores > current_cores else "AT MAXIMUM"
    elif cpu_low:
        recommended_cores = max(current_cores - cpu_scale_step, 2)
        cpu_action = "SCALE DOWN" if recommended_cores < current_cores else "AT MINIMUM"
    else:
        recommended_cores = current_cores
        cpu_action = "MAINTAIN"

    if memory_high:
        recommended_memory = min(current_memory + memory_scale_step, 32)
        memory_action = "SCALE UP" if recommended_memory > current_memory else "AT MAXIMUM"
    elif memory_low:
        recommended_memory = max(current_memory - memory_scale_step, 4)
        memory_action = "SCALE DOWN" if recommended_memory < current_memory else "AT MINIMUM"
    else:
        recommended_memory = current_memory
        memory_action = "MAINTAIN"

    active_scaling = [
        label for label, decision in (("CPU", cpu_action), ("MEMORY", memory_action))
        if decision in ("SCALE UP", "SCALE DOWN")
    ]
    active_decisions = [
        decision for decision in (cpu_action, memory_action)
        if decision in ("SCALE UP", "SCALE DOWN")
    ]
    if len(active_decisions) == 2 and active_decisions[0] != active_decisions[1]:
        action = "MIXED SCALING"
    elif len(active_decisions) == 2:
        action = active_decisions[0]
    elif len(active_decisions) == 1:
        action = f"{active_scaling[0]} {active_decisions[0]}"
    else:
        action = "MAINTAIN"

    # Build a separate chronological replay to demonstrate cooldown behavior.
    # It starts from the same sidebar allocations and applies each interval in order.
    history_cpu = starting_cpu_allocation
    history_memory = starting_memory_allocation
    cpu_cooldown_left = 0
    memory_cooldown_left = 0
    simulation_records = []

    for position in range(len(prediction_df)):
        row = prediction_df.iloc[position]
        cpu_now = float(row["predicted_cpu_util"])
        memory_now = float(row["predicted_memory_util"])
        cpu_before = history_cpu
        memory_before = history_memory
        cpu_previous = None
        memory_previous = None

        if position > 0:
            previous_row = prediction_df.iloc[position - 1]
            cpu_previous = float(previous_row["predicted_cpu_util"])
            memory_previous = float(previous_row["predicted_memory_util"])

        cpu_high_hist = cpu_previous is not None and cpu_now >= CPU_THRESHOLD and cpu_previous >= CPU_THRESHOLD
        cpu_low_hist = cpu_previous is not None and cpu_now < CPU_SCALE_DOWN_THRESHOLD and cpu_previous < CPU_SCALE_DOWN_THRESHOLD
        memory_high_hist = memory_previous is not None and memory_now >= MEMORY_THRESHOLD and memory_previous >= MEMORY_THRESHOLD
        memory_low_hist = memory_previous is not None and memory_now < MEMORY_SCALE_DOWN_THRESHOLD and memory_previous < MEMORY_SCALE_DOWN_THRESHOLD

        if cpu_cooldown_left > 0:
            cpu_cooldown_left -= 1
            cpu_action_hist = "COOLDOWN"
        elif cpu_high_hist and history_cpu < 16:
            history_cpu = min(history_cpu + cpu_scale_step, 16)
            cpu_action_hist = "SCALE UP" if history_cpu > cpu_before else "AT MAXIMUM"
            if history_cpu > cpu_before:
                cpu_cooldown_left = cooldown_intervals
        elif cpu_low_hist and history_cpu > 2:
            history_cpu = max(history_cpu - cpu_scale_step, 2)
            cpu_action_hist = "SCALE DOWN" if history_cpu < cpu_before else "AT MINIMUM"
            if history_cpu < cpu_before:
                cpu_cooldown_left = cooldown_intervals
        else:
            cpu_action_hist = "MAINTAIN"

        if memory_cooldown_left > 0:
            memory_cooldown_left -= 1
            memory_action_hist = "COOLDOWN"
        elif memory_high_hist and history_memory < 32:
            history_memory = min(history_memory + memory_scale_step, 32)
            memory_action_hist = "SCALE UP" if history_memory > memory_before else "AT MAXIMUM"
            if history_memory > memory_before:
                memory_cooldown_left = cooldown_intervals
        elif memory_low_hist and history_memory > 4:
            history_memory = max(history_memory - memory_scale_step, 4)
            memory_action_hist = "SCALE DOWN" if history_memory < memory_before else "AT MINIMUM"
            if history_memory < memory_before:
                memory_cooldown_left = cooldown_intervals
        else:
            memory_action_hist = "MAINTAIN"

        simulation_records.append({
            "interval": row["interval"],
            "predicted_cpu_util": cpu_now,
            "predicted_memory_util": memory_now,
            "cpu_before": cpu_before,
            "cpu_after": history_cpu,
            "cpu_action": cpu_action_hist,
            "memory_before": memory_before,
            "memory_after": history_memory,
            "memory_action": memory_action_hist,
            "cpu_cooldown_remaining": cpu_cooldown_left,
            "memory_cooldown_remaining": memory_cooldown_left,
        })

    allocation_history_df = pd.DataFrame(simulation_records)
    selected_simulation = allocation_history_df.iloc[current_position]

    # ------------------------------------------------------
    # DISPLAY PREDICTIONS
    # ------------------------------------------------------

    st.info(
        f"Predictions for workload interval: "
        f"{selected_interval}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted CPU Utilization",
        f"{predicted_cpu:.2f}%"
    )

    c2.metric(
        "Predicted Memory Utilization",
        f"{predicted_memory:.2f}%"
    )

    c3.metric(
        "Overall Predictive Scaling",
        action
    )

    # Show the independent decisions so a high memory forecast
    # does not hide a valid CPU scale-down recommendation.
    st.subheader("Independent Resource Scaling Decisions")
    action_col1, action_col2 = st.columns(2)

    action_col1.metric(
        "CPU Scaling Action",
        cpu_action,
        delta=f"{recommended_cores - current_cores:+d} cores"
    )

    action_col2.metric(
        "Memory Scaling Action",
        memory_action,
        delta=f"{recommended_memory - current_memory:+d} GB"
    )

    st.caption(
        f"Cooldown setting: {cooldown_intervals} interval(s). "
        "The selected-interval recommendation uses the sidebar starting allocation; "
        "the chronological history below replays all intervals and enforces cooldown "
        "independently for CPU and memory."
    )

    if memory_high and recommended_memory == current_memory:
        st.warning(
            "Predicted memory utilization is above the scale-up threshold, "
            "but the selected memory allocation is already at the dashboard "
            "limit of 32 GB. The dashboard cannot recommend more memory "
            "without changing the configured VM capacity limit."
        )

    st.divider()

    # ------------------------------------------------------
    # PREVIOUS INTERVAL VALIDATION
    # ------------------------------------------------------

    st.subheader(
        "Consecutive Interval Validation"
    )

    if previous_cpu is not None:

        p1, p2 = st.columns(2)

        p1.metric(
            "Previous CPU Prediction",
            f"{previous_cpu:.2f}%"
        )

        p2.metric(
            "Previous Memory Prediction",
            f"{previous_memory:.2f}%"
        )

        st.caption(
            f"Current thresholds — CPU: scale up at {CPU_THRESHOLD}% / "
            f"scale down below {CPU_SCALE_DOWN_THRESHOLD}%; "
            f"Memory: scale up at {MEMORY_THRESHOLD}% / "
            f"scale down below {MEMORY_SCALE_DOWN_THRESHOLD}%. "
            "Each resource must satisfy its threshold in both the "
            "current and immediately previous interval."
        )

    else:

        st.warning(
            "First workload interval: previous interval "
            "predictions are unavailable."
        )

    st.divider()

    # ------------------------------------------------------
    # RESOURCE ALLOCATION
    # ------------------------------------------------------

    st.subheader(
        "Recommended Resource Allocation"
    )

    r1, r2, r3, r4 = st.columns(4)

    r1.metric(
        "Current CPU",
        f"{current_cores} cores"
    )

    r2.metric(
        "Recommended CPU",
        f"{recommended_cores} cores"
    )

    r3.metric(
        "Current Memory",
        f"{current_memory} GB"
    )

    r4.metric(
        "Recommended Memory",
        f"{recommended_memory} GB"
    )

    st.caption(
        f"Live simulation settings: CPU changes by {cpu_scale_step} core(s) "
        f"and memory changes by {memory_scale_step} GB per scaling decision."
    )

    # ------------------------------------------------------
    # UTILIZATION PROGRESS
    # ------------------------------------------------------

    st.subheader(
        "Predicted Resource Utilization"
    )

    st.progress(
        max(0.0, min(1.0, predicted_cpu / 100)),
        text="Predicted CPU utilization"
    )

    st.progress(
        max(0.0, min(1.0, predicted_memory / 100)),
        text="Predicted Memory utilization"
    )

    st.divider()

    # ------------------------------------------------------
    # PREDICTION HISTORY
    # ------------------------------------------------------

    st.subheader(
        "XGBoost Prediction History"
    )

    prediction_history = prediction_df[
        [
            "interval",
            "predicted_cpu_util",
            "predicted_memory_util"
        ]
    ]

    history_plot = prediction_history.melt(
        id_vars="interval",
        var_name="Resource",
        value_name="Predicted Utilization (%)"
    )

    fig_predictions = px.line(
        history_plot,
        x="interval",
        y="Predicted Utilization (%)",
        color="Resource",
        title="CPU and Memory Predicted Utilization"
    )

    st.plotly_chart(
        fig_predictions,
        use_container_width=True
    )

    st.subheader("Sequential Allocation History")
    history_columns = [
        "interval", "predicted_cpu_util", "predicted_memory_util",
        "cpu_before", "cpu_after", "cpu_action",
        "memory_before", "memory_after", "memory_action",
        "cpu_cooldown_remaining", "memory_cooldown_remaining"
    ]
    st.dataframe(
        allocation_history_df[history_columns],
        use_container_width=True,
        hide_index=True
    )

    allocation_col1, allocation_col2 = st.columns(2)
    with allocation_col1:
        fig_cpu_alloc = px.line(
            allocation_history_df,
            x="interval",
            y="cpu_after",
            title="Sequential CPU Allocation (cores)",
            markers=True
        )
        st.plotly_chart(fig_cpu_alloc, use_container_width=True)
    with allocation_col2:
        fig_memory_alloc = px.line(
            allocation_history_df,
            x="interval",
            y="memory_after",
            title="Sequential Memory Allocation (GB)",
            markers=True
        )
        st.plotly_chart(fig_memory_alloc, use_container_width=True)

else:

    st.warning(
        "XGBoost predictions are currently unavailable. "
        "Please connect the original 25-feature workload dataset."
    )

    st.write(
        "The trained models are loaded, but prediction "
        "requires the original model input features."
    )


st.caption(
    "The interactive predictive scaling section uses "
    "trained XGBoost predictions. It recommends resource "
    "allocations through a sequential simulation with per-resource cooldown. "
    "It does not provision actual cloud resources or rerun CloudSim. CloudSim policy results shown below are loaded from the exported CSV."
)


st.divider()


# ==========================================================
# 11. PROJECT OVERVIEW
# ==========================================================

st.header("Project Results Overview")

total_intervals = int(optimized_df["interval"].nunique())
total_policies = int(cloudsim_df["policy"].nunique())

cpu_wastage = pd.to_numeric(optimized_df["cpu_wastage"], errors="coerce").mean()
memory_wastage = pd.to_numeric(optimized_df["memory_wastage"], errors="coerce").mean()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Workload Intervals", f"{total_intervals:,}")
m2.metric("CloudSim Policies", total_policies)
m3.metric("Average CPU Wastage", f"{cpu_wastage:.2f}" if pd.notna(cpu_wastage) else "N/A")
m4.metric("Average Memory Wastage", f"{memory_wastage:.2f} GB" if pd.notna(memory_wastage) else "N/A")

overview_policy_sla = (
    cloudsim_df.groupby("policy", dropna=False)
    .agg(
        intervals=("interval", "nunique"),
        cpu_sla_violations=("cpu_sla_violation", "sum"),
        memory_sla_violations=("memory_sla_violation", "sum")
    )
    .reset_index()
)

st.subheader("SLA Validation by CloudSim Policy")
st.caption("SLA violations are reported separately for each policy, not combined across policies.")
st.dataframe(overview_policy_sla, use_container_width=True, hide_index=True)

st.divider()


# ==========================================================

# 12. RESOURCE OPTIMIZATION TABS
# ==========================================================

st.header(
    "CPU and Memory Resource Optimization"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "CPU Optimization",
    "Memory Optimization",
    "CloudSim Comparison",
    "Interval Explorer"
])


# ==========================================================
# TAB 1 - CPU OPTIMIZATION
# ==========================================================

with tab1:

    st.subheader(
        "Actual CPU Requirement vs Optimized Allocation"
    )

    cpu_plot = optimized_df[
        [
            "interval",
            "actual_required_cpu",
            "optimized_cpu_allocation"
        ]
    ].melt(
        id_vars="interval",
        var_name="Allocation Type",
        value_name="CPU Cores"
    )

    fig_cpu = px.line(
        cpu_plot,
        x="interval",
        y="CPU Cores",
        color="Allocation Type",
        title="CPU Requirement vs Optimized CPU Allocation"
    )

    st.plotly_chart(
        fig_cpu,
        use_container_width=True
    )

    cpu_waste_plot = px.line(
        optimized_df,
        x="interval",
        y="cpu_wastage",
        title="CPU Resource Wastage Across Intervals"
    )

    st.plotly_chart(
        cpu_waste_plot,
        use_container_width=True
    )

    st.metric(
        "Average CPU Resource Wastage",
        f"{cpu_wastage:.2f} cores"
    )


# ==========================================================
# TAB 2 - MEMORY OPTIMIZATION
# ==========================================================

with tab2:

    st.subheader(
        "Actual Memory Requirement vs Optimized Allocation"
    )

    memory_plot = optimized_df[
        [
            "interval",
            "actual_required_memory",
            "optimized_memory_allocation"
        ]
    ].melt(
        id_vars="interval",
        var_name="Allocation Type",
        value_name="Memory (GB)"
    )

    fig_memory = px.line(
        memory_plot,
        x="interval",
        y="Memory (GB)",
        color="Allocation Type",
        title="Memory Requirement vs Optimized Allocation"
    )

    st.plotly_chart(
        fig_memory,
        use_container_width=True
    )

    memory_waste_plot = px.line(
        optimized_df,
        x="interval",
        y="memory_wastage",
        title="Memory Resource Wastage Across Intervals"
    )

    st.plotly_chart(
        memory_waste_plot,
        use_container_width=True
    )

    st.metric(
        "Average Memory Resource Wastage",
        f"{memory_wastage:.2f} GB"
    )


# ==========================================================
# TAB 3 - CLOUDSIM POLICY COMPARISON
# ==========================================================

with tab3:

    st.subheader(
        "CloudSim Policy Comparison"
    )

    # Build summary using available columns

    aggregation = {
        "intervals": (
            "interval", "nunique"
        ),

        "cpu_sla_violations": (
            "cpu_sla_violation", "sum"
        ),

        "memory_sla_violations": (
            "memory_sla_violation", "sum"
        )
    }

    if "execution_time_seconds" in cloudsim_df.columns:

        aggregation["average_execution_time"] = (
            "execution_time_seconds", "mean"
        )

    if "cloudlet_finished" in cloudsim_df.columns:

        aggregation["completed_cloudlets"] = (
            "cloudlet_finished", "sum"
        )

    if "vm_created" in cloudsim_df.columns:

        aggregation["vm_creation_count"] = (
            "vm_created", "sum"
        )

    policy_summary = cloudsim_df.groupby(
        "policy"
    ).agg(
        **aggregation
    ).reset_index()


    st.dataframe(
        policy_summary,
        use_container_width=True
    )

    # SLA comparison

    fig_sla = px.bar(
        policy_summary.melt(
            id_vars="policy",
            value_vars=[
                "cpu_sla_violations",
                "memory_sla_violations"
            ],
            var_name="SLA Type",
            value_name="Violations"
        ),
        x="policy",
        y="Violations",
        color="SLA Type",
        barmode="group",
        title="SLA Violation Comparison"
    )

    st.plotly_chart(
        fig_sla,
        use_container_width=True
    )

    # Execution time comparison

    if "average_execution_time" in policy_summary.columns:

        fig_execution = px.bar(
            policy_summary,
            x="policy",
            y="average_execution_time",
            title="Average Cloudlet Execution Time by Policy"
        )

        st.plotly_chart(
            fig_execution,
            use_container_width=True
        )

    # CPU allocation comparison

    allocation_plot = cloudsim_df.groupby(
        ["interval", "policy"]
    )[
        "allocated_cpu_cores"
    ].mean().reset_index()

    fig_allocation = px.line(
        allocation_plot,
        x="interval",
        y="allocated_cpu_cores",
        color="policy",
        title="CPU Allocation Comparison Across Policies"
    )

    st.plotly_chart(
        fig_allocation,
        use_container_width=True
    )

    # Memory allocation comparison

    memory_allocation_plot = cloudsim_df.groupby(
        ["interval", "policy"]
    )[
        "allocated_memory_gb"
    ].mean().reset_index()

    fig_memory_allocation = px.line(
        memory_allocation_plot,
        x="interval",
        y="allocated_memory_gb",
        color="policy",
        title="Memory Allocation Comparison Across Policies"
    )

    st.plotly_chart(
        fig_memory_allocation,
        use_container_width=True
    )


# ==========================================================
# TAB 4 - INTERVAL EXPLORER
# ==========================================================

with tab4:

    st.subheader(
        "Explore Workload Intervals"
    )

    explorer_intervals = optimized_df["interval"].tolist()

    selected_explorer_interval = st.selectbox(
        "Select workload interval",
        explorer_intervals,
        key="interval_explorer_select"
    )

    selected_optimized = optimized_df[
        optimized_df["interval"]
        == selected_explorer_interval
    ]

    selected_cloudsim = cloudsim_df[
        cloudsim_df["interval"]
        == selected_explorer_interval
    ]

    st.write(
        "### Optimized Allocation"
    )

    st.dataframe(
        selected_optimized,
        use_container_width=True
    )

    st.write(
        "### CloudSim Policy Results"
    )

    st.dataframe(
        selected_cloudsim,
        use_container_width=True
    )

    # Show ML predictions for selected interval

    if prediction_available:

        selected_prediction = prediction_df[
            prediction_df["interval"]
            == selected_explorer_interval
        ]

        if not selected_prediction.empty:

            st.write(
                "### XGBoost Predictions"
            )

            st.dataframe(
                selected_prediction[
                    [
                        "interval",
                        "predicted_cpu_util",
                        "predicted_memory_util"
                    ]
                ],
                use_container_width=True
            )



# ==========================================================
# 13. EXTENDED VALIDATION: SCENARIOS, BENCHMARKS, PERFORMANCE
# ==========================================================

st.divider()
st.header("Extended System Validation")

st.caption(
    "This section adds reproducible scenario stress tests, policy benchmarking, "
    "runtime measurements and a documented model-monitoring plan. "
    "Synthetic scenarios are derived from the current exported prediction trace; "
    "they are not additional real workload traces and do not rerun CloudSim."
)

# ----------------------------------------------------------
# A. MULTIPLE WORKLOAD SCENARIO STRESS TESTS
# ----------------------------------------------------------

st.subheader("1. Workload Scenario Stress Testing")

if prediction_available:
    base_cpu = prediction_df["predicted_cpu_util"].to_numpy(dtype=float)
    base_memory = prediction_df["predicted_memory_util"].to_numpy(dtype=float)
    scenario_index = np.arange(len(prediction_df), dtype=float)

    scenario_profiles = {
        "Low": (np.full(len(base_cpu), 0.55), np.full(len(base_memory), 0.55)),
        "Normal": (np.full(len(base_cpu), 1.00), np.full(len(base_memory), 1.00)),
        "Peak": (np.full(len(base_cpu), 1.25), np.full(len(base_memory), 1.25)),
        "Burst": (
            np.where((scenario_index.astype(int) % 12) < 3, 1.55, 0.85),
            np.where((scenario_index.astype(int) % 12) < 3, 1.50, 0.88)
        ),
        "Fluctuating": (
            1.0 + 0.30 * np.sin(2 * np.pi * scenario_index / 18.0),
            1.0 + 0.25 * np.sin(2 * np.pi * scenario_index / 15.0 + 0.8)
        )
    }

    def replay_scenario(cpu_values, memory_values):
        """Replay the configured threshold/cooldown policy on one scenario."""
        cpu_capacity = int(current_cores)
        memory_capacity = int(current_memory)
        cpu_cooldown = 0
        memory_cooldown = 0
        cpu_up = cpu_down = memory_up = memory_down = 0
        cpu_allocations = []
        memory_allocations = []
        actions = []

        for i in range(len(cpu_values)):
            cpu_before = cpu_capacity
            memory_before = memory_capacity
            prev_cpu = cpu_values[i - 1] if i > 0 else None
            prev_memory = memory_values[i - 1] if i > 0 else None

            cpu_high = prev_cpu is not None and cpu_values[i] >= CPU_THRESHOLD and prev_cpu >= CPU_THRESHOLD
            cpu_low = prev_cpu is not None and cpu_values[i] < CPU_SCALE_DOWN_THRESHOLD and prev_cpu < CPU_SCALE_DOWN_THRESHOLD
            mem_high = prev_memory is not None and memory_values[i] >= MEMORY_THRESHOLD and prev_memory >= MEMORY_THRESHOLD
            mem_low = prev_memory is not None and memory_values[i] < MEMORY_SCALE_DOWN_THRESHOLD and prev_memory < MEMORY_SCALE_DOWN_THRESHOLD

            if cpu_cooldown > 0:
                cpu_cooldown -= 1
                cpu_action = "COOLDOWN"
            elif cpu_high and cpu_capacity < 16:
                cpu_capacity = min(16, cpu_capacity + cpu_scale_step)
                cpu_action = "SCALE UP" if cpu_capacity > cpu_before else "MAINTAIN"
                if cpu_capacity > cpu_before:
                    cpu_up += 1
                    cpu_cooldown = cooldown_intervals
            elif cpu_low and cpu_capacity > 2:
                cpu_capacity = max(2, cpu_capacity - cpu_scale_step)
                cpu_action = "SCALE DOWN" if cpu_capacity < cpu_before else "MAINTAIN"
                if cpu_capacity < cpu_before:
                    cpu_down += 1
                    cpu_cooldown = cooldown_intervals
            else:
                cpu_action = "MAINTAIN"

            if memory_cooldown > 0:
                memory_cooldown -= 1
                memory_action = "COOLDOWN"
            elif mem_high and memory_capacity < 32:
                memory_capacity = min(32, memory_capacity + memory_scale_step)
                memory_action = "SCALE UP" if memory_capacity > memory_before else "MAINTAIN"
                if memory_capacity > memory_before:
                    memory_up += 1
                    memory_cooldown = cooldown_intervals
            elif mem_low and memory_capacity > 4:
                memory_capacity = max(4, memory_capacity - memory_scale_step)
                memory_action = "SCALE DOWN" if memory_capacity < memory_before else "MAINTAIN"
                if memory_capacity < memory_before:
                    memory_down += 1
                    memory_cooldown = cooldown_intervals
            else:
                memory_action = "MAINTAIN"

            cpu_allocations.append(cpu_capacity)
            memory_allocations.append(memory_capacity)
            actions.append((cpu_action, memory_action))

        return {
            "CPU scale-ups": cpu_up,
            "CPU scale-downs": cpu_down,
            "Memory scale-ups": memory_up,
            "Memory scale-downs": memory_down,
            "Average CPU allocation (cores)": float(np.mean(cpu_allocations)),
            "Average memory allocation (GB)": float(np.mean(memory_allocations)),
            "CPU allocation range": f"{min(cpu_allocations)}–{max(cpu_allocations)}",
            "Memory allocation range": f"{min(memory_allocations)}–{max(memory_allocations)}",
            "Intervals replayed": len(cpu_values)
        }

    scenario_rows = []
    scenario_predictions = {}
    scenario_trace_frames = []
    scenario_runtime_start = time.perf_counter()

    for scenario_name, (cpu_factor, memory_factor) in scenario_profiles.items():
        scenario_cpu = np.clip(base_cpu * cpu_factor, 0, 100)
        scenario_memory = np.clip(base_memory * memory_factor, 0, 100)
        scenario_predictions[scenario_name] = (scenario_cpu, scenario_memory)
        scenario_trace_frames.append(pd.DataFrame({
            "scenario": scenario_name,
            "interval": prediction_df["interval"].to_numpy(),
            "synthetic_cpu_utilization_percent": scenario_cpu,
            "synthetic_memory_utilization_percent": scenario_memory
        }))
        result = replay_scenario(scenario_cpu, scenario_memory)
        result["Scenario"] = scenario_name
        scenario_rows.append(result)

    scenario_simulation_seconds = time.perf_counter() - scenario_runtime_start
    scenario_results_df = pd.DataFrame(scenario_rows)
    scenario_results_df = scenario_results_df[
        ["Scenario"] + [c for c in scenario_results_df.columns if c != "Scenario"]
    ]

    st.info(
        "Scenario method: Low and Peak scale the original predicted utilization trace; "
        "Burst injects periodic short spikes; Fluctuating applies a sinusoidal variation. "
        "All five scenarios reuse the same interval count and scaling policy settings."
    )
    st.dataframe(scenario_results_df, use_container_width=True, hide_index=True)

    selected_scenario = st.selectbox(
        "Inspect scenario utilization profile",
        list(scenario_profiles.keys()),
        key="validation_scenario_select"
    )
    selected_cpu_scenario, selected_memory_scenario = scenario_predictions[selected_scenario]
    scenario_plot_df = pd.DataFrame({
        "Interval": prediction_df["interval"],
        "CPU utilization (%)": selected_cpu_scenario,
        "Memory utilization (%)": selected_memory_scenario
    }).melt(id_vars="Interval", var_name="Resource", value_name="Scenario utilization (%)")
    scenario_fig = px.line(
        scenario_plot_df,
        x="Interval",
        y="Scenario utilization (%)",
        color="Resource",
        title=f"{selected_scenario} Scenario — Synthetic Utilization Profile"
    )
    st.plotly_chart(scenario_fig, use_container_width=True)

    st.metric(
        "Time to replay all five scenarios",
        f"{scenario_simulation_seconds:.4f} seconds"
    )
    st.download_button(
        "Download workload scenario summary",
        data=scenario_results_df.to_csv(index=False),
        file_name="workload_scenario_validation.csv",
        mime="text/csv"
    )
    scenario_traces_df = pd.concat(scenario_trace_frames, ignore_index=True)
    st.download_button(
        "Download all five synthetic scenario traces",
        data=scenario_traces_df.to_csv(index=False),
        file_name="synthetic_workload_scenario_traces.csv",
        mime="text/csv"
    )
else:
    st.warning("Scenario stress testing requires successful CPU and memory model predictions.")

# ----------------------------------------------------------
# B. BASELINE / POLICY BENCHMARK
# ----------------------------------------------------------

st.subheader("2. STATIC vs Reactive vs Optimized ML Benchmark")

st.caption(
    "The table below summarizes the CloudSim results already exported in "
    "week8_cloudsim_simulation_results.csv. It does not execute new CloudSim runs."
)

benchmark_aggregation = {
    "Intervals": ("interval", "nunique"),
    "CPU SLA violations": ("cpu_sla_violation", "sum"),
    "Memory SLA violations": ("memory_sla_violation", "sum"),
    "Average allocated CPU (cores)": ("allocated_cpu_cores", "mean"),
    "Average allocated memory (GB)": ("allocated_memory_gb", "mean"),
    "Average actual CPU (cores)": ("actual_cpu_cores", "mean"),
    "Average actual memory (GB)": ("actual_memory_gb", "mean")
}
if "execution_time_seconds" in cloudsim_df.columns:
    cloudsim_df["execution_time_seconds"] = pd.to_numeric(
        cloudsim_df["execution_time_seconds"], errors="coerce"
    )
    benchmark_aggregation["Average execution time (seconds)"] = (
        "execution_time_seconds", "mean"
    )

benchmark_df = cloudsim_df.groupby("policy").agg(**benchmark_aggregation).reset_index()
benchmark_df["Estimated CPU wastage (cores)"] = (
    benchmark_df["Average allocated CPU (cores)"]
    - benchmark_df["Average actual CPU (cores)"]
).clip(lower=0)
benchmark_df["Estimated memory wastage (GB)"] = (
    benchmark_df["Average allocated memory (GB)"]
    - benchmark_df["Average actual memory (GB)"]
).clip(lower=0)

st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

policy_names = benchmark_df["policy"].astype(str).str.upper()
expected_policy_labels = {
    "STATIC": "STATIC",
    "EXISTING_DYNAMIC": "EXISTING_DYNAMIC (reactive)",
    "OPTIMIZED_ML": "OPTIMIZED_ML"
}
benchmark_coverage = []
for expected, display_name in expected_policy_labels.items():
    found = bool(policy_names.str.contains(expected, regex=False).any())
    benchmark_coverage.append({
        "Expected baseline": display_name,
        "Found in exported CloudSim results": "Yes" if found else "No"
    })
st.dataframe(pd.DataFrame(benchmark_coverage), use_container_width=True, hide_index=True)

st.caption(
    "Wastage estimates are calculated as max(average allocated resource − "
    "average actual used resource, 0). Confirm that the CloudSim 'actual' "
    "columns represent resource usage in the same units before using these "
    "estimates in the final report. The separate optimized-results CSV retains "
    "the project's exported cpu_wastage and memory_wastage calculations."
)

if "Average execution time (seconds)" not in benchmark_df.columns:
    st.warning(
        "Execution-time comparison is unavailable because the CloudSim CSV "
        "does not contain execution_time_seconds."
    )

# ----------------------------------------------------------
# C. PERFORMANCE MEASUREMENTS
# ----------------------------------------------------------

st.subheader("3. Performance Measurements")

performance_rows = []

if prediction_available:
    total_predicted_rows = len(prediction_df)
    inference_seconds = float(prediction_elapsed_seconds)
    performance_rows.append({
        "Measurement": "CPU + memory model inference",
        "Measured value": f"{inference_seconds:.6f} seconds",
        "Interpretation": f"{total_predicted_rows:,} rows processed; "
                          f"{(inference_seconds / max(total_predicted_rows, 1)) * 1000:.4f} ms per row"
    })

performance_rows.append({
    "Measurement": "Dashboard data/model preparation",
    "Measured value": f"{time.perf_counter() - APP_START_TIME:.4f} seconds",
    "Interpretation": "Server-side elapsed time since script start; not browser rendering or network load time"
})

if "scenario_simulation_seconds" in locals():
    performance_rows.append({
        "Measurement": "Five-scenario scaling replay",
        "Measured value": f"{scenario_simulation_seconds:.6f} seconds",
        "Interpretation": f"{len(scenario_profiles)} synthetic scenarios over {len(prediction_df):,} intervals"
    })

if "execution_time_seconds" in cloudsim_df.columns and cloudsim_df["execution_time_seconds"].notna().any():
    performance_rows.append({
        "Measurement": "CloudSim execution time",
        "Measured value": f"{cloudsim_df['execution_time_seconds'].mean():.6f} seconds (mean)",
        "Interpretation": "Reported by the existing CloudSim export; not measured by this dashboard run"
    })

st.dataframe(pd.DataFrame(performance_rows), use_container_width=True, hide_index=True)
st.warning(
    "A true browser dashboard load-time measurement requires browser-side profiling "
    "(for example, Chrome DevTools Lighthouse). This app reports server-side preparation "
    "time only and does not label it as full page-load time."
)

# ----------------------------------------------------------
# D. MODEL MONITORING AND RETRAINING STRATEGY
# ----------------------------------------------------------

st.subheader("4. Model Monitoring and Retraining Strategy")

st.markdown(
    """
    **Recommended monitoring policy (documented strategy; retraining is not automatic):**

    | Monitor | Suggested trigger | Recommended response |
    |---|---|---|
    | CPU prediction error | Rolling MAE increases by more than 20% versus the validated baseline for 3 consecutive evaluation windows | Investigate feature quality and retrain the CPU model |
    | Memory prediction error | Rolling MAE increases by more than 20% versus the validated baseline for 3 consecutive evaluation windows | Investigate feature quality and retrain the memory model |
    | Workload feature drift | Population Stability Index (PSI) ≥ 0.20 for an important feature, or ≥ 0.25 for a critical feature | Review workload shift; retrain if drift is persistent and labels are available |
    | Scheduled review | Every 30 days, or after a major workload/platform change | Re-evaluate model quality and scaling policy |
    | Post-retraining acceptance | New model improves validation error and does not worsen SLA performance | Promote only after validation; retain previous model for rollback |

    **Important:** Prediction error can only be calculated when ground-truth CPU and memory utilization
    labels for the same intervals are available. The allocation/requirement columns in the
    optimization export are not automatically treated as utilization labels. Feature drift
    also requires a saved training/reference distribution; the current dashboard does not
    assume that reference data exists.
    """
)

monitoring_checks = []
for target_label, possible_columns in [
    ("CPU utilization ground truth", ["actual_cpu_util_percent", "actual_cpu_utilization", "cpu_util_actual"]),
    ("Memory utilization ground truth", ["actual_memory_util_percent", "actual_memory_utilization", "memory_util_actual"])
]:
    found_column = next(
        (column for column in possible_columns if column in test_features_df.columns),
        None
    )
    monitoring_checks.append({
        "Monitoring input": target_label,
        "Available in current test-feature export": "Yes" if found_column else "No",
        "Detected column": found_column or "Not detected"
    })

monitoring_checks.append({
    "Monitoring input": "Saved training/reference feature distribution",
    "Available in current test-feature export": "No",
    "Detected column": "Not included in current dashboard inputs"
})
st.dataframe(pd.DataFrame(monitoring_checks), use_container_width=True, hide_index=True)

st.info(
    "Current implementation: monitoring/retraining triggers are documented for the project "
    "and data availability is checked. Automatic retraining, PSI calculation and model "
    "replacement are intentionally not enabled."
)


# ==========================================================
# 14. DOWNLOAD PROJECT RESULTS
# ==========================================================

st.divider()

st.header(
    "Download Project Results"
)

d1, d2 = st.columns(2)


with d1:

    st.download_button(
        "Download CloudSim Results",
        data=cloudsim_df.to_csv(index=False),
        file_name="cloudsim_results.csv",
        mime="text/csv"
    )


with d2:

    st.download_button(
        "Download Optimized Results",
        data=optimized_df.to_csv(index=False),
        file_name="optimized_results.csv",
        mime="text/csv"
    )


# Download predictions when available

if prediction_available:

    st.download_button(
        "Download XGBoost Predictions",
        data=prediction_df.to_csv(index=False),
        file_name="xgboost_predictions.csv",
        mime="text/csv"
    )


# ==========================================================
# 15. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Intelligent Cloud Resource Allocation | "
    "Machine Learning and CloudSim Based Analysis | "
    "CPU and Memory XGBoost Predictive Scaling"
)
