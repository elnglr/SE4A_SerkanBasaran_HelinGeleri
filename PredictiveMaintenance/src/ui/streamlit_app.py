"""

Streamlit web dashboard for the Predictive Maintenance Monitor.

Run from the project root (after train.py has produced the models):
    streamlit run src/ui/streamlit_app.py

The pipeline runs in a background thread and the page shows the state held by
the same Dashboard observers, so the Observer design is
identical in both modes:

    DataStreamer -> MLEngine -> AlertManager, Dashboard and HistoryLog

*The Operator* drives the stream (start / pause / resume / stop and the replay
rate) from a bar under the charts, through IStreamControl (RASD FR-20 /
FSM-1). 

*The Manager* switches the active model from the sidebar at runtime, which
calls MLEngine.set_strategy() without restarting the stream (FR-18).

The live region refreshes on a timer using st.fragment so the rest of the page stays
responsive.

"""

import os
import sys
import json
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd
import altair as alt
import streamlit as st

from src.streaming.data_streamer import DataStreamer
from src.ml.ml_engine import MLEngine
from src.alerting.alert_manager import AlertManager
from src.historylog.history_log import HistoryLog
from src.ui.dashboard import Dashboard
from src.core.events import StreamState
from src.paths import DATA_PATH, METRICS_PATH


from src.ml.strategies.random_forest_strategy import RandomForestStrategy
from src.ml.strategies.decision_tree_strategy import DecisionTreeStrategy
from src.ml.strategies.xgboost_strategy import XGBoostStrategy

# The Strategies chosen so far, If the one wants to replace with the ones own, 
# it is possible to extend it.
STRATEGIES = {
    "DecisionTree": DecisionTreeStrategy,
    "RandomForest": RandomForestStrategy,
    "XGBoost": XGBoostStrategy,
}
# Decision Tree is the default: it has the best anomaly-detection recall on the
# AI4I hold-out set among the three models (see train.py / README).
DEFAULT_STRATEGY = "DecisionTree"
RATE_OPTIONS = [0.1, 0.5, 1.0, 2.0, 5.0]     # seconds per row, within FR-2 range

# Color definitions for the failure modes severities
SEV_COLOR = {"HIGH": "red", "MEDIUM": "orange", "LOW": "gray"}


# Wire DataStreamer -> MLEngine -> {AlertManager, Dashboard, HistoryLog} once per session.

# Create and connect the components once. The stream starts STOPPED (FSM-1) and
# the operator presses Start in the control bar under the charts to begin.
def build_pipeline():
    streamer =   DataStreamer(DATA_PATH, delay=1.0, limit=1000)
    engine =     MLEngine(STRATEGIES[DEFAULT_STRATEGY]())
    alerts =     AlertManager()
    dashboard =  Dashboard(alert_manager=alerts)
    history =    HistoryLog()

    # Attach the observers
    streamer.attach(engine)
    engine.attach(alerts)
    engine.attach(dashboard)
    engine.attach(history)         # extra Observer, no change to the publishers

    return {"streamer": streamer, "engine": engine, "alerts": alerts,
            "dashboard": dashboard, "history": history, "thread": None}


# Start (or restart) the replay in a background thread.
# Only starts from a not-running state (STOPPED or ENDED). If a previous
# thread is still finishing after a stop, we wait briefly for it to exit so we
# never run two streams at once.
def start_stream(pipeline):

    streamer = pipeline["streamer"]
    if not streamer.can_start:
        return                      # already STREAMING or PAUSED: no-op

    old = pipeline["thread"]
    if old is not None and old.is_alive():
        old.join(timeout=1.0)   # brief wait for a just-stopped stream to actually exit

    # start() replays from the first row, so the observers must forget the previous
    # run first. 
    pipeline["dashboard"].reset()

    # streamer.start() blocks (it's the replay loop), so it must run off the main thread
    # or the Streamlit UI freeze until the whole dataset finished.
    thread = threading.Thread(target=streamer.start, daemon=True)
    pipeline["thread"] = thread
    thread.start()


# Load the per-model recall numbers that train.py wrote, for the footer caption.
def load_recall_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f).get("anomaly_recall", {})
    return {}   # train.py hasn't been run yet: footer will show n/a (please: run train.py)


#  Convert the latest ClassificationResults data from the dashboard into a DataFrame suitable for plotting.
def results_dataframe(results):
    rows = []
    for r in results:
        b = r.bundle   # the SensorBundle carried by each ClassificationResult
        rows.append({
            "reading": b.udi,
            "air_temp": b.air_temp,
            "process_temp": b.process_temp,
            "rpm": b.rotational_speed,
            "torque": b.torque,
            "tool_wear": b.tool_wear,
            "mode": r.mode.name,
            "anomaly": bool(r.is_anomaly),
        })
    return pd.DataFrame(rows)


# Generic line chart (used for temperature, speed and tool wear).
def line_chart(df, fields, y_title, names=None):
    # Reshape wide (one column per sensor) to long (one row per point) 
    # so Altair can color/plot each field as its own series.
    long = df.melt(id_vars=["reading"], value_vars=fields,
                   var_name="series", value_name="value")
    if names:
        long["series"] = long["series"].map(lambda f: names.get(f, f))
    show_legend = len(fields) > 1   # single-series charts (rpm, tool wear) don't need one
    return (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("reading:Q", title="reading (UDI)"),
            y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None,
                            legend=alt.Legend(orient="top") if show_legend else None),
        )
        .properties(height=180)
    )


# Torque line chart with red dots marking the readings classified as anomalies.
def torque_chart(df):
    base = alt.Chart(df).encode(x=alt.X("reading:Q", title="reading (UDI)"))
    # The continuous torque trend line.
    line = base.mark_line(color="#4c78a8").encode(
        y=alt.Y("torque:Q", title="Torque [Nm]", scale=alt.Scale(zero=False))
    )
    # Overlay: only the rows flagged as anomalies, drawn as red dots on top of the line.
    points = (
        base.transform_filter("datum.anomaly")
        .mark_point(color="#d62728", size=45, filled=True)
        .encode(y="torque:Q", tooltip=["reading:Q", "mode:N", "torque:Q"])
    )
    return (line + points).properties(height=180)   # layer the two charts together


# Read-only detail text for the alert pop-up (viewing does not acknowledge).
def alert_details(a):
    return (
        "**Alert #%d - %s (%s)**\n\n"
        "Severity: %s\n\n"
        "Time: %s\n\n"
        "Torque: %.1f Nm  |  Tool wear: %.0f min\n\n"
        "Air temp: %.1f K  |  Process temp: %.1f K  |  Speed: %.0f rpm"
        % (a.id, a.mode.name, a.mode.label, a.severity.name,
           a.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
           a.values["torque"], a.values["tool_wear"], a.values["air_temp"],
           a.values["process_temp"], a.values["rotational_speed"])
    )

def on_model_change(pipeline):
    engine = pipeline["engine"]
    choice = st.session_state.model_choice
    if choice != engine.active_strategy_name:
        # Swap the Strategy object in the running MLEngine; the stream keeps going.
        engine.set_strategy(STRATEGIES[choice]())


# Acknowledge callbacks (FR-17). Streamlit runs an on_click callback before the
# fragment body is re-executed, so the alert list the body reads is already up to
# date and no explicit st.rerun() is needed to make the card disappear.
def ack_one(alerts, alert_id):
    alerts.acknowledge(alert_id, user="operator")


def ack_all(alerts):
    n = alerts.acknowledge_all(user="operator")
    # One confirmation for the whole batch, not one per alert.
    st.toast("%d alert%s acknowledged" % (n, "" if n == 1 else "s"))


# Sidebar holds only the model switch (Maintenance Manager, FR-18)
def sidebar_controls(pipeline):
    engine = pipeline["engine"]
    st.sidebar.header("Model")

    options = list(STRATEGIES.keys())

    if "model_choice" not in st.session_state:
        st.session_state.model_choice = engine.active_strategy_name

    st.sidebar.selectbox("Active model", options, key="model_choice",
                         on_change=on_model_change, args=(pipeline,))

    
# Stream-control bar (Operator, FR-20 / FSM-1), shown under the charts.
# Each button is enabled only when its transition is valid in the current state,
# so an invalid press is not possible.
def stream_controls(pipeline):

    streamer = pipeline["streamer"]
    st.markdown("**Stream control** - state: `%s`" % streamer.state.name)


    # 4 equal-width buttons + a wider column for the rate selectbox.
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 2])


    # Start: greyed out unless can_start (FSM: only from STOPPED/ENDED). Clears the
    # previous run's data and replays from row 0 on a background thread.
    if c1.button("Start", use_container_width=True,
                 disabled=not streamer.can_start,
                 help="Begin replaying from the first row"):
        start_stream(pipeline)

    # Pause: greyed out unless can_pause (only while STREAMING). It flips the
    # streamer's FSM state; the background thread's own loop checks it and blocks.
    if c2.button("Pause", use_container_width=True,
                 disabled=not streamer.can_pause,
                 help="Halt but keep the position"):
        streamer.pause()

    # Resume: greyed out unless can_resume (only while PAUSED). Puts the FSM back
    # to STREAMING so the same background thread continues from where it left.
    if c3.button("Resume", use_container_width=True,
                 disabled=not streamer.can_resume,
                 help="Continue from where it was paused"):
        streamer.resume()

    # Stop: greyed out unless can_stop (STREAMING or PAUSED). Forces the FSM to
    # STOPPED. the Replay loop notices and exits without hitting StreamEnded, and
    # the next Start begins again from row 0 (position is not kept, unlike pause).
    if c4.button("Stop", use_container_width=True,
                 disabled=not streamer.can_stop,
                 help="Stop; the next Start replays from the beginning"):
        streamer.stop()


    # Rate selector is always enabled (unlike the buttons above): the operator can
    # change speed regardless of stream state, it just takes effect once streaming.
    rate = c5.selectbox(
        "Replay rate (seconds per row)", RATE_OPTIONS, key="rate",
        index=RATE_OPTIONS.index(streamer.delay) if streamer.delay in RATE_OPTIONS else 2)
    if rate != streamer.delay:
        streamer.set_rate(rate)


# Build (or reuse) the pipeline once per session, then draw the page.
def main():
    st.set_page_config(page_title="Predictive Maintenance Monitor", layout="wide")
    # st.session_state survives reruns within a browser tab, so the pipeline (and
    # its background thread) is only built once, not on every Streamlit rerun.
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = build_pipeline()
    pipeline = st.session_state.pipeline
    engine = pipeline["engine"]
    recall_metrics = load_recall_metrics()

    st.title("Predictive Maintenance Monitor")
    sidebar_controls(pipeline)



    # Live , refreshed once a second 
    # Everything the operator watches while streaming: KPIs, charts, stream
    # controls, active alerts and the footer. Re-runs on its own every second
    # via st.fragment, without rerunning (or blocking) the rest of the page.
    @st.fragment(run_every="1s")
    def live_region():

        dashboard = pipeline["dashboard"]
        alerts = pipeline["alerts"]
        streamer = pipeline["streamer"]
        results = dashboard.recent_results()      # last `history` readings, for the charts
        total, anomalies = dashboard.totals()      # running counts over the whole run
        active = alerts.get_active_alerts()        # unacknowledged alerts, for the right column
        status = dashboard.status()                # NORMAL / ANOMALY / STREAM ENDED

        # status badge + top KPI row 
        status_color = {"NORMAL": "green", "ANOMALY": "red",
                        "STREAM ENDED": "gray"}.get(status, "gray")
        st.markdown("Status: :%s[**%s**]" % (status_color, status))

        rate = (100.0 * anomalies / total) if total else 0.0   # guard against 0/0 before any data
        # 4 side-by-side KPI tiles summarizing the run so far.
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Readings processed", total)
        k2.metric("Anomalies detected", anomalies)
        k3.metric("Anomaly rate", "%.1f %%" % rate)
        k4.metric("Active model", engine.active_strategy_name)

        st.divider()
        left, right = st.columns([3, 2], gap="large")

        #  LEFT COLUMN: sensor trend charts + stream controls 
        with left:
            st.subheader("Live sensor trends")
            if results:
                # One shared DataFrame feeds all four charts below.
                df = results_dataframe(results)


                # Torque with anomaly markers.
                st.altair_chart(torque_chart(df), use_container_width=True)

                # Air temp + process temp on one shared chart
                st.altair_chart(
                    line_chart(df, ["air_temp", "process_temp"], "Temperature [K]",
                               names={"air_temp": "Air temp",
                                      "process_temp": "Process temp"}),
                    use_container_width=True)

                # Rotational speed on its own chart.
                st.altair_chart(line_chart(df, ["rpm"], "Speed [rpm]"),
                                use_container_width=True)

                # Tool wear on its own chart (steadily increasing until the tool is replaced).
                st.altair_chart(line_chart(df, ["tool_wear"], "Tool wear [min]"),
                                use_container_width=True)
                

            elif streamer.state == StreamState.STOPPED:
                # No results  and nothing running: the operator hasn't pressed Start.
                st.info("Stream is stopped. Press Start below to begin.")
            else:
                # STREAMING/PAUSED but the first reading hasn't arrived at the dashboard yet.
                st.info("Waiting for data...")

            # Stream controls are put on under the charts, next to what they act on.
            st.divider()
            stream_controls(pipeline)

        #  RIGHT COLUMN: active alerts list, grouped by severity
        with right:
            head = st.columns([3, 2])
            head[0].subheader("Active alerts")
            # Acknowledge-all: one action, one confirmation notification (FR-17).
            if active:
                head[1].button("Acknowledge all", on_click=ack_all, args=(alerts,))

            # List active alerts by severity for the three counter badges.
            counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}

            for a in active:
                counts[a.severity.name] += 1
            s1, s2, s3 = st.columns(3)
            s1.markdown(":red[HIGH] %d" % counts["HIGH"])
            s2.markdown(":orange[MEDIUM] %d" % counts["MEDIUM"])
            s3.markdown(":gray[LOW] %d" % counts["LOW"])

            if not active:
                st.success("No active alerts.")
            # Newest alert first, one notification per alert.
            for a in reversed(active):
                color = SEV_COLOR.get(a.severity.name, "gray")
                with st.container(border=True):
                    st.markdown("**%s - %s**  :%s[%s]"
                                % (a.mode.name, a.mode.label, color, a.severity.name))
                    st.caption("Alert #%d at %s"
                               % (a.id, a.timestamp.strftime("%H:%M:%S")))
                    b1, b2 = st.columns(2)

                    # Click to open a read-only pop-up; viewing does not acknowledge.
                    with b1.popover("Details", use_container_width=True):
                        st.markdown(alert_details(a))
                    b2.button("Acknowledge", key="ack_%d" % a.id,
                              use_container_width=True,
                              on_click=ack_one, args=(alerts, a.id))

        #  footer (RASD NFR-1, FR-9)
        st.divider()
        last_lat, p95_lat = dashboard.latency_stats()
        model_recall = recall_metrics.get(engine.active_strategy_name)
        recall_txt = ("%.2f" % model_recall) if model_recall is not None \
            else "n/a (run train.py)"
            
        # The number of rows published by the publisher but never received by the Control Panel (for example, 
        # the Control Panel temporarily fell behind).This number must normally be 0.
        dropped = max(0, streamer.published_count - total)
        st.caption(
            "end-to-end latency: last %.2f s, p95 %.2f s (bound 2 s)  |  "
            "hold-out anomaly recall (%s): %s  |  records dropped: %d  |  "
            "stream: %s at %.1f s/row"
            % (last_lat, p95_lat, engine.active_strategy_name, recall_txt,
               dropped, streamer.state.name, streamer.delay))

    live_region()


if __name__ == "__main__":
    main()
