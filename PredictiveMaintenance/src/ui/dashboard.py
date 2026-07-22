"""
Dashboard: a Concrete Observer of the MLEngine.

It keeps the most recent classification results (for the live trends and the
status badge) and reads active alerts from the AlertManager when the Dasbhboard renders
(the "Dashboard uses AlertManager.getActiveAlerts()" dependency in the design).

This class holds the state and a simple console render(). 
The Streamlit app in streamlit_app.py reuses the very same Dashboard object to draw the web UI, so
the Observer design is identical in both run modes.
"""

import threading
from collections import deque
from datetime import datetime

from src.core.interfaces import Observer
from src.core.events import ClassificationResult, StreamEnded, FailureMode


class Dashboard(Observer):

    # Keep a reference to the AlertManager and set up the bounded history buffers.
    def __init__(self, alert_manager, history=200):
        self.alert_manager = alert_manager
        self._lock = threading.Lock()
        self._recent = deque(maxlen=history)   # recent ClassificationResults
        self._latencies = deque(maxlen=history)  # end-to-end latency samples [s]
        self._last_mode = FailureMode.NORMAL
        self._stream_ended = False
        self._total = 0                        # all results seen
        self._anomalies = 0                    # results that were anomalous

    # Called when the operator restarts the stream: start() replays from the first row,
    def reset(self):
        with self._lock:
            self._recent.clear()
            self._latencies.clear()
            self._last_mode = FailureMode.NORMAL
            self._stream_ended = False
            self._total = 0
            self._anomalies = 0

    # Observer callback from MLEngine: record the result (and its latency) or note StreamEnded.
    def update(self, event):
        if isinstance(event, ClassificationResult):
            # End-to-end latency: from the bundle being published to it being
            # received here (RASD NFR-1, the 2-second bound).
            latency = (datetime.now() - event.bundle.timestamp).total_seconds()
            with self._lock:
                self._recent.append(event)
                self._latencies.append(latency)
                self._last_mode = event.mode
                self._total += 1
                if event.is_anomaly:
                    self._anomalies += 1
        elif isinstance(event, StreamEnded):
            with self._lock:
                self._stream_ended = True

    # Give the running counts (total_seen, anomalies) for the footer stats in the UI.
    def totals(self):
        with self._lock:
            return self._total, self._anomalies

    # Compute the end-to-end latency in seconds shown in the footer (NFR-1: must stay under 2 s).
    def latency_stats(self):
        with self._lock:
            samples = list(self._latencies)
        if not samples:
            return 0.0, 0.0
        ordered = sorted(samples)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        return samples[-1], p95



    # Read helpers used by the console render and by the Streamlit app 

    # Snapshot of the last data from classification results.
    def recent_results(self):
        with self._lock:
            return list(self._recent)

    # One-word status for the badge: ended, normal, or an active anomaly.
    def status(self):
        with self._lock:
            if self._stream_ended:
                return "STREAM ENDED"
            return "NORMAL" if self._last_mode == FailureMode.NORMAL else "ANOMALY"

    # Pull the currently active alerts straight from the AlertManager (not stored here).
    def active_alerts(self):
        return self.alert_manager.get_active_alerts()

    # Print one line summarizing current status, last reading and alert count.
    def render(self):
        """Plain text render, used by the headless pipeline run."""
        status = self.status()
        alerts = self.active_alerts()
        last = self.recent_results()[-1] if self.recent_results() else None
        line = "[status: %s]" % status
        if last is not None:
            b = last.bundle
            line += " last UDI %d -> %s" % (b.udi, last.mode.name)
        line += " | active alerts: %d" % len(alerts)
        print(line)
