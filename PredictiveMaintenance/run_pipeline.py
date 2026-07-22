"""
Run the whole pipeline without the web UI (headless), for a quick check.

Run from the project root (after train.py built the models):
    python run_pipeline.py --rows 300 --delay 0.0 --strategy RandomForest

It wires the components exactly as in the Design Document:

    DataStreamer  --(SensorBundle)-->  MLEngine  --ClassificationResult-->  AlertManager
                                                  --ClassificationResult-->  Dashboard

and prints every alert as it is raised, then a short summary at the end.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.streaming.data_streamer import DataStreamer
from src.ml.ml_engine import MLEngine
from src.alerting.alert_manager import AlertManager
from src.historylog.history_log import HistoryLog
from src.ui.dashboard import Dashboard
from src.core.interfaces import Observer
from src.core.events import ClassificationResult
from src.paths import DATA_PATH

from src.ml.strategies.random_forest_strategy import RandomForestStrategy
from src.ml.strategies.decision_tree_strategy import DecisionTreeStrategy
from src.ml.strategies.xgboost_strategy import XGBoostStrategy

STRATEGIES = {
    "DecisionTree": DecisionTreeStrategy,
    "RandomForest": RandomForestStrategy,
    "XGBoost": XGBoostStrategy,
}


# Extra observer that prints anomalies as they pass through the pipeline.
class AlertPrinter(Observer):

    def update(self, event):
        if isinstance(event, ClassificationResult) and event.is_anomaly:
            b = event.bundle
            print("ALERT  UDI %d  %s (%s)  torque=%.1f  tool_wear=%.0f"
                  % (b.udi, event.mode.name, event.mode.label,
                     b.torque, b.tool_wear))


def main():
    parser = argparse.ArgumentParser(description="Run the monitoring pipeline.")
    parser.add_argument("--rows", type=int, default=300,
                        help="number of dataset rows to replay")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds between rows (use a small value for a demo)")
    parser.add_argument("--strategy", default="DecisionTree",
                        choices=list(STRATEGIES.keys()))
    args = parser.parse_args()

    strategy = STRATEGIES[args.strategy]()
    streamer = DataStreamer(DATA_PATH, delay=args.delay, limit=args.rows)
    engine = MLEngine(strategy)
    alerts = AlertManager()
    dashboard = Dashboard(alert_manager=alerts)
    history = HistoryLog()

    # Wire the pipeline.
    streamer.attach(engine)          # DataStreamer -> MLEngine
    engine.attach(alerts)            # MLEngine -> AlertManager
    engine.attach(dashboard)         # MLEngine -> Dashboard
    engine.attach(history)           # MLEngine -> HistoryLog (persist, FR-14)
    engine.attach(AlertPrinter())    # MLEngine -> console printer

    print("active strategy: %s" % engine.active_strategy_name)
    print("replaying %d rows...\n" % args.rows)
    streamer.start()

    print("")
    print("done. rows published: %d" % streamer.published_count)
    print("alerts raised: %d" % len(alerts.get_log()))
    print("active (unacknowledged) alerts: %d" % len(alerts.get_active_alerts()))
    dashboard.render()


if __name__ == "__main__":
    main()
