"""
DataStreamer: the Data Source of the Pipeline (Concrete Subject in the Observer pattern).

It reads the AI4I CSV and replays it one row at a time with a adjustable
delay, publishing each row as a SensorBundle to its observers(MLEgine).

When the file csv is finished it publishes a StreamEnded event. This simulates a live sensor feed
using the static dataset with some delay mentioned above.

The stream lifecycle follows (RASD FR-20 / FSM-1): STOPPED -> STREAMING -> (PAUSED) ->ENDED. 
The operator can drive it from the dashboard.
"""

import time
import threading

from src.core.interfaces import Subject
from src.core.events import StreamEnded, StreamState
from src.preprocessing import load_dataset, row_to_bundle

# Bounds of the inter-arrival delay, from RASD FR-2: [100 ms, 5 s].
MIN_DELAY = 0.1
MAX_DELAY = 5.0


class DataStreamer(Subject):

    # Set the CSV source, replay delay/limit and start in the STOPPED state.
    def __init__(self, csv_path, delay=1.0, limit=None):
        Subject.__init__(self)
        self.csv_path = csv_path
        self.delay = delay            # seconds between consecutive rows (default 1 s)
        self.limit = limit            # optional cap on number of rows (for demos)
        self._state = StreamState.STOPPED
        self._published = 0

        # Every call to start() claims a new run id. A replay loop keeps running
        # only while its own id is still the current one
        self._run_id = 0
        self._run_lock = threading.Lock()

    # Current FSM state (STOPPED/STREAMING/PAUSED/ENDED), read-only from outside.
    @property
    def state(self):
        return self._state

    # How many rows have been published so far in the current run.
    @property
    def published_count(self):
        return self._published

    # Which controls are valid in the current state (FSM-1). The dashboard uses
    # these to enable/disable the buttons, so an invalid press is not possible.
    @property
    def can_start(self):
        # Start begins from the first row; only from a not-running state.
        return self._state in (StreamState.STOPPED, StreamState.ENDED)

    # True only while actually streaming (pausing an already-paused/stopped stream makes no sense).
    @property
    def can_pause(self):
        return self._state == StreamState.STREAMING

    # True only when paused (resume only makes sense from PAUSED).
    @property
    def can_resume(self):
        return self._state == StreamState.PAUSED

    # True while running, paused or not (stop is always allowed then).
    @property
    def can_stop(self):
        return self._state in (StreamState.STREAMING, StreamState.PAUSED)

    #  stream controls (RASD FR-20 / FSM-1), called from the dashboard 
    # # Limit the row delay while the stream is running and apply a new delay value.
    def set_rate(self, delay):
        self.delay = max(MIN_DELAY, min(MAX_DELAY, float(delay)))

    # Move the FSM from STREAMING to PAUSED.
    def pause(self):
        if self._state == StreamState.STREAMING:
            self._state = StreamState.PAUSED

    # Move the FSM from PAUSED back to STREAMING.
    def resume(self):
        if self._state == StreamState.PAUSED:
            self._state = StreamState.STREAMING

    # Push the FSM to STOPPED, ending any running replay loop.
    def stop(self):
        self._state = StreamState.STOPPED

    # Sleep in small amount so pause/stop are noticed (~50 ms) almost immediately.
    # Also leaves at once if a newer run has been started.
    def _wait(self, seconds, run_id):

        end = time.time() + seconds
        while self._state == StreamState.STREAMING and run_id == self._run_id:
            remaining = end - time.time()
            if remaining <= 0:
                return
            time.sleep(min(0.05, remaining))

    # Main replay loop: read the CSV row by row, publish a bundle per row, and
    # end with a StreamEnded event once the dataset (or the operator) says so.
    def start(self):

        #  the new run id invalidates any replay loop still finishing from a
        #  previous Start, so a Stop -> Start cycle can never end up with two
        #  threads publishing into the same observers.
        with self._run_lock:
            self._run_id += 1
            my_run = self._run_id
            self._state = StreamState.STREAMING
            self._published = 0

        df = load_dataset(self.csv_path)
        if self.limit is not None:
            df = df.head(self.limit)

        for _, row in df.iterrows():
            # Wait here while paused, but leave immediately if stopped/superseded.
            while self._state == StreamState.PAUSED and my_run == self._run_id:
                time.sleep(0.05)
            if my_run != self._run_id:
                return    # a newer start() took over, this loop is stale
            if self._state == StreamState.STOPPED:
                return    # stopped by the operator, no StreamEnded event

            bundle = row_to_bundle(row)
            self.notify_observers(bundle)
            self._published += 1
            self._wait(self.delay, my_run)
            if my_run != self._run_id or self._state == StreamState.STOPPED:
                return    # stopped or superseded during the inter-row wait

        # End of the dataset: reach the final ENDED state (FR-5).
        # Only the current run is allowed to publish it.
        if my_run != self._run_id:
            return
        self._state = StreamState.ENDED
        self.notify_observers(StreamEnded(total_published=self._published))
