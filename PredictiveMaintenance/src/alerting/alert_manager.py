"""
AlertManager: a Concrete Observer of the MLEngine.

For every classification result that is not NORMAL it creates an Alert.
It keeps a full log of every alert raised and a set
of currently active (not acknowledged) alerts that the Dashboard can query.

The log is also appended to a file alerts.csv, so alerts
can be recovered from a restart of the dashboard
"""

import os
import csv
import threading
from datetime import datetime

from src.core.interfaces import Observer
from src.core.events import (
    ClassificationResult, StreamEnded, Alert, SEVERITY_BY_MODE, Severity,
)
from src.paths import ALERT_LOG


class AlertManager(Observer):

    # Set up empty in-memory state and prepare the CSV log file.
    def __init__(self, log_path=ALERT_LOG):
        self._lock = threading.Lock()
        self._log = []                 # every alert ever raised (in memory)
        self._active = {}              # id -> Alert (not yet acknowledged)
        self._next_id = 1
        self._log_path = log_path
        self._init_log_file()

    # Create the alerts.csv file with a header row if it doesn't exist yet.
    def _init_log_file(self):

        # Create the log file with a header
        if not self._log_path:
            return
        os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        if not os.path.exists(self._log_path):
            with open(self._log_path, "w", newline="") as f:
                # Set the header row for the CSV file
                csv.writer(f).writerow(
                    ["id", "timestamp", "mode", "severity", "torque",
                     "tool_wear", "air_temp", "process_temp", "rotational_speed"])

    # Append a single alert as one row to alerts.csv.
    def _append_to_file(self, alert):
        if not self._log_path:
            return
        v = alert.values
        with open(self._log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [alert.id, alert.timestamp.isoformat(), alert.mode.name,
                 alert.severity.name, v["torque"], v["tool_wear"], v["air_temp"],
                 v["process_temp"], v["rotational_speed"]])

    # Observer callback from MLEngine: raise an alert on any non-NORMAL result, ignore StreamEnded.
    def update(self, event):
        if isinstance(event, ClassificationResult):
            if event.is_anomaly:
                self.raise_alert(event)
        elif isinstance(event, StreamEnded):
            # Nothing to do on end of stream; the log stays available.
            pass

    
    # Build an Alert from a classification result, store it as active, and log it to disk.
    def raise_alert(self, result):
        severity = SEVERITY_BY_MODE.get(result.mode, Severity.LOW)
        with self._lock:
            alert = Alert(
                id=self._next_id,
                timestamp=result.timestamp,
                mode=result.mode,
                severity=severity,
                values=result.bundle.values(),
            )
            self._next_id += 1
            self._log.append(alert)
            self._active[alert.id] = alert
        self._append_to_file(alert)
        return alert

    # Mark one active alert as acknowledged and remove it from the active set.
    def acknowledge(self, alert_id, user):
        with self._lock:
            alert = self._active.pop(alert_id, None)
            if alert is not None:
                alert.acknowledged = True
                alert.ack_user = user
                alert.ack_time = datetime.now()
        return alert

    # Acknowledge every currently active alert in one batch.
    # Returns the number of alerts acknowledged, so the dashboard can show a
    # single confirmation notification for the whole batch
    def acknowledge_all(self, user):
        now = datetime.now()
        with self._lock:
            ids = list(self._active.keys())
            for alert_id in ids:
                alert = self._active.pop(alert_id)
                alert.acknowledged = True
                alert.ack_user = user
                alert.ack_time = now
        return len(ids)

    # Return the alerts that are still unacknowledged (for the dashboard).
    def get_active_alerts(self):
        with self._lock:
            return list(self._active.values())

    # Return the full history of every alert ever raised.
    def get_log(self):
        with self._lock:
            return list(self._log)
