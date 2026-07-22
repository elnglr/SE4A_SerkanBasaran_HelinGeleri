# Real-Time Predictive Maintenance

Software Engineering for Automation project.
Read the AI4I dataset -> imitating sensor, classfying every reading (NORMAL or one of five failure modes) and raisingalerts on a dashboard.

The code follows the architecture in the Design Document:

    DataStreamer  ->  MLEngine  ->  AlertManager
                            |->  Dashboard
                            \->  HistoryLog

built on two design patterns:
  - Observer  : DataStreamer and MLEngine are Subjects; MLEngine, AlertManager
                and Dashboard are Observers (1-to-N, push mode).
  - Strategy  : MLEngine provides prediction to an interchangeable
                PredictionStrategy (Random Forest, Decision Tree or XGBoost),
                swappable at runtime.

## Folder layout

    predictive_maintenance/
      data/ai4i2020.csv            the dataset
      models/                      trained models are written here by train.py
      src/
        core/events.py             SensorBundle, ClassificationResult, Alert, FailureMode
        core/interfaces.py         Subject, Observer, PredictionStrategy
        preprocessing.py           feature building + single-label target
        streaming/data_streamer.py DataStreamer (ConcreteSubject)
        ml/ml_engine.py            MLEngine (Observer + Subject + Context)
        ml/strategies/             RandomForest / DecisionTree / XGBoost strategies
        alerting/alert_manager.py  AlertManager (ConcreteObserver) + alert log file
        historylog/history_log.py  HistoryLog (ConcreteObserver) -> logs/history.csv
        ui/dashboard.py            Dashboard observer (state, latency, console render)
        ui/streamlit_app.py        the web dashboard (stream controls, alerts, footer)
      logs/                        alert and history logs written at runtime
      train.py                     trains and saves the three models
      run_pipeline.py              runs the pipeline headless (no web UI)
      requirements.txt

## Install

**Python check** This is the only thing you must have beforehand. 
Python 3.9 or newer works, the project was developed on 3.13.

    python --version

If that prints an error, install Python from <https://www.python.org/downloads/>
(on Windows, tick *"Add Python to PATH"* in the installer). On some systems the
command is `python3` instead of `python` - if so, use `python3` everywhere below.

**Step 1 - create a virtual environment.** This keeps the project's libraries in
a local `venv/` folder instead of installing them system-wide, so nothing else on
the machine is affected and you can delete the folder to undo everything.

    python -m venv venv

**Step 2 - activate it.** The command differs per operating system and shell:

    Windows (PowerShell)      venv\Scripts\Activate.ps1
    Windows (cmd.exe)         venv\Scripts\activate.bat
    macOS / Linux (bash, zsh) source venv/bin/activate

Your prompt should now start with `(venv)`. You need to repeat this step in every
new terminal you open; steps 1 and 3 are done only once.

**Step 3 - install everything automatically.**

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

That single `-r requirements.txt` command reads the file, fetches every package
listed in it from PyPI together with their own dependencies, and installs them
into `venv/`. It takes a couple of minutes on a first run.

**Step 4 - verify.**

    python -c "import pandas, sklearn, xgboost, streamlit, altair; print('checked')"

If it prints `checked`, continue to the *Run* section.

### If something goes wrong

* **Installing `xgboost` fails.** It is only needed for the third prediction
  strategy. You can delete the `xgboost` line from `requirements.txt` and rerun
  step 3 - `train.py` skips the model if the library is missing, and the other
  two strategies (Decision Tree, Random Forest) keep working. Do not select
  "XGBoost" in the dashboard in that case.

* **You do not want the notebook.** The last three lines of `requirements.txt`
  (`matplotlib`, `seaborn`, `jupyter`) are only used by `data_analysis.ipynb`.
  Removing them does not affect the pipeline or the dashboard.

## Run

1) Train the models (writes files into models/). Takes a few seconds:

    python train.py

2) Run the pipeline without the UI, as a quick check:

    python run_pipeline.py

   If you want to change how it runs, three optional flags are available:

    --rows N          how many rows of the dataset to replay      (default 300)
    --delay S         seconds to wait between two rows            (default 0.0)
    --strategy NAME   DecisionTree, RandomForest or XGBoost       (default DecisionTree)

   `--rows` is just a length limit: the file has 10,000 rows, and `--rows 400`
   means "stream the first 400, then stop". Keep it in the hundreds - failures
   are rare in this dataset (3.4% of the rows), so a very small value such as 50
   may produce no alerts at all.

   `--delay 0.0` replays everything instantly, which is what you want for a quick
   check. Use a value like `1.0` to watch it arrive at one reading per second,
   the way the dashboard shows it.

    python run_pipeline.py --rows 400 --delay 0.5 --strategy XGBoost

   You can always list the flags with `python run_pipeline.py --help`.

3) Run the web dashboard:

    streamlit run src/ui/streamlit_app.py

   The stream starts stopped: 
   press *Start* in the control bar under the charts to begin. 
   From there you can Pause, Resume and Stop it and change the replay rate. 
   Each button is enabled only when its transition is valid in the current state. 
   *Stop* rewinds to the first row (*Pause* keeps the
   position, *Resume* will run the simulation again), 
   and starting again clears the previous run from the charts.

   Switch the active model from the sidebar while the stream is playing
   to see the runtime strategy switch. Click "Details" on an alert card
   to open a read-only pop-up, and "Acknowledge all" to clear the active alerts
   with one confirmation.



