# Aura — Injury Risk Capstone

Aura is a sports session check-in: enter six measurements, see the model's risk
estimate, and get plain-language guidance about the strongest contributing
signals. The interface is designed for athletes rather than experiment tracking.

## Launch the website and local LLM (Windows)

### First launch

1. Clone or pull this repository onto a Windows x64 computer. Open PowerShell
   in the repository root: the folder containing `start_demo.ps1` and `Project`.
2. Run this command to set up and launch **both the website and the LLM**:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
```

3. Allow several minutes for the first setup. The launcher supplies `uv`, Python,
   project dependencies, portable Ollama if needed, and the free `qwen2.5:1.5b`
   model. Keep an internet connection available and allow several GB of disk space.
4. Wait until the terminal prints:

```text
Demo ready: http://127.0.0.1:8765/demo
Local LLM: qwen2.5:1.5b. Press Ctrl+C to stop the web server.
```

5. The browser opens automatically. If it does not, open
   [Aura](http://127.0.0.1:8765/demo) yourself.
6. Select **Low Risk example** or **High Risk example**. The prediction appears
   first; the assistant explanation and next steps appear automatically after
   the local model responds. The first response can take longer while it loads.

The website runs at `127.0.0.1:8765` and Ollama runs at `127.0.0.1:11434`.
No API key, account, subscription, or GPU is required. Runtime/model downloads
stay local and are ignored by Git. On a different computer the launcher downloads
them again; the fitted XGBoost classifier is already included in the repository.

### Launch again for a demo

From the repository root, run the same command:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
```

Once setup is complete, it works offline. Keep the terminal open while using the
site. Press **Ctrl+C** to stop the website; Ollama remains in the background and
is reused on the next launch.

If you already have `uv` available, you can also launch both services directly
from `Project/`:

```powershell
uv run --locked python demo.py
```

### Optional: start the LLM and website separately

These steps assume first-time setup has completed. Use two PowerShell terminals,
both opened in `Project/`.

**Terminal 1 — local LLM:** If Ollama is already running, reuse it. Otherwise,
start the portable runtime with the same model-storage location as the launcher:

```powershell
$env:OLLAMA_MODELS = Join-Path $PWD '.local-llm/models'
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_NO_CLOUD = '1'
& .\.local-llm\runtime\ollama.exe serve
```

If first-time setup reused an existing system Ollama service, start it with
`ollama serve` using its usual model-storage settings instead of the portable
configuration above. Keep this terminal open when running Ollama manually.

**Terminal 2 — website:**

```powershell
uv run --locked python experiment_view.py
```

Open [Aura](http://127.0.0.1:8765/demo). This command serves the website; the LLM
must already be running with `qwen2.5:1.5b` downloaded. If `uv` was downloaded by
the Windows launcher rather than installed on your PATH, use this command instead:

```powershell
& .\.local-llm\tools\uv.exe run --locked python experiment_view.py
```

### Startup troubleshooting

| Problem | What to do |
| --- | --- |
| First launch is taking a while | Wait for the runtime/model downloads and the `Demo ready` message. Complete the first setup before class. |
| Browser did not open | Open `http://127.0.0.1:8765/demo` manually. |
| Port 8765 is already in use | Reuse the running website, or stop its terminal with Ctrl+C. With `uv` available, run `uv run --locked python demo.py --port 8766` from `Project/` and open `http://127.0.0.1:8766/demo`. |
| Prediction works but the assistant fails | Stop the website with Ctrl+C, relaunch both services using `start_demo.ps1`, then retry the session check. Check `Project/.local-llm/ollama.log` if Ollama does not start. |
| Manual `ollama serve` reports port 11434 is in use | An Ollama service may already be running. Reuse that service rather than starting another instance. |
| New computer is missing application/model files | Commit and push the application and `Project/demo_model/` files, then pull the updated repository. `.venv` and `.local-llm` are recreated locally. |

To check whether the local LLM service has the required model, run:

```powershell
(Invoke-RestMethod http://127.0.0.1:11434/api/tags).models.name
```

The output should include `qwen2.5:1.5b`. Running the main launcher downloads it
when missing.

### What to demonstrate

1. Select **Low Risk example**: all six fields fill in and the model predicts Low
   Risk (about 6.0% High Risk probability).
2. The local LLM automatically explains the biggest contributing signals and
   displays practical recovery or training steps after the prediction. Use
   **Refresh guidance** to generate it again, or **Retry guidance** if it failed.
3. Select **High Risk example**: the model predicts High Risk (about 80.1%).
4. Read its automatically generated guidance, then change a measurement and
   predict again. Old explanations clear when inputs change, and a new check
   generates guidance for the updated values.

Recovery and hydration use 0–100 sliders, sleep quality uses 0–10, and stress
uses 0–1. Their number boxes also accept manual entries. Fatigue index and
training load are non-negative manual inputs with no invented upper limit.
Sliders and number boxes stay synchronized, including when loading examples.
Initial values are study medians. The model accepts valid score-scale values
outside its observed training range and identifies those inputs in the result;
estimates for such inputs may be less reliable.

The page shows probability, the actual 22.54% decision threshold, all six local
SHAP contributions, and the generated explanation separately. LLM output does
not determine the classification. The LLM describes associations in the fitted
model. General training tips are selected separately using the contributing
inputs and conservative training guidance; the model does not establish that
changing an input prevents injury. Comparisons use study medians, not clinical
cutoffs. Counterintuitive statistical patterns do not become advice to reduce
hydration, sleep, or recovery. Generated wording may vary by runtime.

General guidance references:
[AAOS safe exercise](https://www.orthoinfo.org/staying-healthy/fitness--exercise/safe-exercise/)
and [AIS training-load planning](https://www.ausport.gov.au/ais/position_statements/training-load-in-relation-to-loading-and-unloading-phases-of-training).

### Reproducible predictions after a pull

`Project/demo_model/model.ubj` and `metadata.json` contain the fitted six-feature
XGBoost model from run **355**, imputation metadata, temperature, threshold, and
verified example values. The app checks the model hash at startup. Inference does
not depend on a local experiment database, training CSV, or retraining. Include
these model files and all new application files in the commit you push; an
uncommitted local file will not arrive on another computer after a pull.

The example probabilities are final-model predictions. The displayed Brier
0.0877 and macro F1 0.7244 are five-fold validation metrics, not metrics of an
individual input. The frozen final model uses the same training/calibration
recipe as the notebook's final fit.

### macOS or Linux

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Ollama](https://ollama.com/download), then run:

```sh
cd Project
uv run --locked python demo.py
```

The launcher starts Ollama if necessary and downloads the same free language
model. The bundled XGBoost model and web app are cross-platform; automatic
portable-runtime installation is provided for Windows x64. In a restricted
school network, perform the first launch before class, while downloads are
allowed, and confirm both example explanations work.

For model experiments and the history dashboard, see [Project/README.md](Project/README.md).
