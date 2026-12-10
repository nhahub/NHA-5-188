# Pose-feature analysis and judge presentation

Start with `presentation/rafiq_judges_analysis.pptx` for the 16-slide talk, or open `rafiq_analysis_report.html` for the full analysis without installing Jupyter. The presentation has editable charts, embedded chart values and native speaker notes. The PDF at `../output/pdf/rafiq_judges_analysis.pdf` is a fixed visual handout.

The executed notebook is `../notebooks/judges_data_analysis.ipynb`. It contains the complete 83-column feature dictionary, data and target checks, missingness, training-only class comparisons, correlation and PCA, grouped baseline results, ablations, permutation sensitivity, uncertainty, and exact error locations. Charts are available in `figures/` as PNG and SVG. Numerical evidence is in `tables/`.

## Reproduce

Run from the repository root in an environment with the project's requirements. `requirements-analysis.txt` records the exact analysis versions, using Python 3.14.6:

```powershell
python analysis/build_analysis.py
```

This executes all nine analysis sections and regenerates the notebook, report, tables and figures. It uses the fitted model in `analysis/model_results/` and verifies the source-data hash. To train again, run:

```powershell
python -m fall_detection.train --windows data/stage3/pose_windows_labeled_final.csv --definitions "data/stage3/feature_definitions 2.csv" --feature-list "data/stage3/feature_columns 2.json" --output analysis/model_results
python analysis/build_analysis.py
```

Alternatively, open the notebook, set `RETRAIN = True`, and run all cells. Training can change when dependencies change. The exact versions and dataset hash for this run are in `analysis_manifest.json`; split IDs and the serialized estimator are in `model_results/`. Bootstrap and permutation seeds are 42. Do not load serialized models from untrusted sources.

The slide builder uses the local bundled Artifact Tool and is retained in `.build/build_slides.mjs` as local support material. To change analytical results, rerun the analysis first and update slide text and calculations together; slides intentionally preserve the evaluated run. The chart workbooks contain snapshots, not live links to the CSV.

## Results to present accurately

- Current Random Forest: 145 test windows, 130 true negatives, 0 false positives, 6 false negatives and 9 true positives. Recall 60%, precision 100%, F1 0.750, average precision 0.876.
- Every one of six test fall recordings has a correctly detected positive window. Call this **positive-window sequence coverage**, not complete event recall. Its Wilson 95% interval is approximately 61%–100%.
- The original notebook stores a different run: 11 true positives, 4 misses and 1 false positive. The report preserves that historical result separately. Its fitted artifact, source hash and dependency environment are unavailable, so the cause of the difference is unresolved.
- Test recordings were already visible in the historical notebook. The new run is a reproducibility benchmark, not newly blinded external validation.
- All feature-family comparisons and model explanations use training/validation data. No new ablation replaced the model based on test results.
- AP means sklearn average precision, not trapezoidal integration of the precision-recall curve. Bootstrap intervals resample recordings, not overlapping rows.

## Suggested 8–10 minute talk

1. Explain the observation unit and why 90.9% accuracy is possible with zero fall recall (slides 2–3).
2. Explain feature meaning, missing endpoints and the strongest training associations (slides 4–6).
3. Show the recording split, baseline comparison and the feature reduction hypothesis (slides 7–10).
4. Explain validation threshold choice, test errors and the distinction between window recall and sequence coverage (slides 11–14).
5. Acknowledge the historical discrepancy and describe the independent evaluation still needed (slides 15–16).

Raw frames/keypoints, excluded-window logs, reliable subject identifiers and aligned event timestamps are absent. The feature table cannot verify visual annotation alignment, pose-estimation accuracy, false alarms per hour, or end-to-end alert latency. The separate fallen-posture auxiliary model is outside the event-classifier analysis.
