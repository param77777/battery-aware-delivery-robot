# Teaching evidence

Run from the repository root:

```powershell
python experiments/teaching/capture.py
powershell -NoProfile -ExecutionPolicy Bypass -File experiments/teaching/make_narration.ps1
python experiments/teaching/render_explainer.py
```

Capture verifies that tracing does not alter actions or Q values and writes `outputs/teaching/planning_backup_trace.json`. Rendering uses Windows fonts and SAPI speech; narration audio goes to `.cache/planning_video/`.

`make_comparison_plots.py` requires separate historical archives under `results/raw/final` and summary tables under `results/tables`. Those large data files are not included in this code-only repository.
