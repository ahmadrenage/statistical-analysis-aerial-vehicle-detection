# Statistical analysis of vehicle detection in aerial imagery

How do detection scores vary with flight altitude, camera angle, weather, time of day and vehicle type? This project compares **392 published scores** from three aerial imagery benchmarks. It pairs each detector with itself across conditions and analyses each benchmark separately.

**Camera angle changes the relationship between altitude and detection performance.** From 30 to 100 metres, all 22 CODrone detectors scored lower at 30°. Their mean AP50 fell by 6.49 percentage points. At 90°, the mean rose by only 0.98 points, with 14 detectors improving and eight declining.

![Mean AP50 at 30, 60 and 100 metres for two camera angles](outputs/fig_codrone_altitude_angle.png)

## Report and presentation

- [Research report in Russian](submission_report/Отчет_Ахмад_Статистические_методы.md) with figures, statistical methods and Python examples
- [Defense slides in Russian (PowerPoint)](presentation/Презентация_Ахмад_Статистические_методы.pptx)
- [Primary hypothesis tests (CSV)](outputs/hypotheses_primary.csv) and [regression summary](outputs/regression_summary.txt)

## Explore the notebooks

The five notebooks contain Russian explanations, Python code and saved results. Each runs independently using [shared Python helpers](scripts/common.py). For a visual overview, start with the descriptive analysis.

| Notebook | What to look for |
| --- | --- |
| [01 · Data validation](notebooks/01_validate_data.ipynb) | Complete detector profiles and checks against published class averages |
| [02 · Descriptive statistics](notebooks/02_descriptive.ipynb) | Means, medians, variation across detectors and six figures |
| [03 · Hypothesis tests](notebooks/03_hypothesis_tests.ipynb) | Paired comparisons, the time trend and Holm-adjusted p-values |
| [04 · Correlation](notebooks/04_correlation.ipynb) | How the altitude relationship differs by camera angle |
| [05 · Regression](notebooks/05_regression.ipynb) | Detector baselines, altitude–angle interaction and supplementary models |

## Data and scope

The [dataset review](data/datasets_review.csv) covers seven candidates. Three provided repeated measurements suitable for the selected comparisons. The [input table](data/metrics_long.csv) contains published scores, so no raw images, model weights or GPU are required.

| Benchmark and source | Records | Detectors | Primary comparisons |
| --- | ---: | ---: | --- |
| [CODrone, Table VI](https://arxiv.org/abs/2504.20032) | 264 | 22 | Three heights and two camera angles. The main analysis uses 132 AP50 scores. |
| [ATR-UMOD, Table 3](https://arxiv.org/abs/2510.13620) | 84 | 4 | Four weather conditions and three times of day |
| [AMVD, Table V](https://arxiv.org/abs/2608.07571) | 44 | 11 | 33 class scores for cars, buses and trucks. The 11 aggregate scores are used for validation. |

Average precision (AP) summarises the precision–recall curve. AP50 uses an intersection-over-union threshold of 0.50. Mean average precision (mAP) averages AP across classes. CODrone and ATR-UMOD cover multiple object classes. AMVD provides the vehicle-specific comparisons. The 392 records include repeated measurements, so the paired tests count detectors as their units.

See [sources.csv](data/sources.csv) for the papers, table references and statistical methods.

## Results

| Hypothesis | Test | Main observation | Holm-adjusted p |
| --- | --- | --- | ---: |
| H1 · Altitude | Wilcoxon signed-rank | Mean AP50 was 2.76 points lower at 100 m than at 30 m across angles. | 0.000160 |
| H2 · Camera angle | Wilcoxon signed-rank | Mean AP50 was 7.60 points higher at 90° than at 30° across heights. | 0.000160 |
| H3 · Weather | Friedman | Mean mAP ranged from 31.38% in fog to 64.42% in cloudy conditions. | 0.000160 |
| H4 · Time of day | Page trend | All four detectors improved from night to morning to afternoon. Mean mAP rose from 36.6% to 60.7%. | 0.000772 |
| H5 · Vehicle type | Friedman | Mean AP was 96.81% for cars, 93.03% for buses and 91.48% for trucks. | 0.000050 |

All five null hypotheses were rejected at the 0.05 level after Holm adjustment. The gaps above describe the observed scores in percentage points. The Friedman tests assess overall differences. The [vehicle follow-up tests](outputs/hypotheses_H5_posthoc.csv) use a separate Holm adjustment for three pairs.

The [correlations](outputs/correlation_tests.csv) help explain the altitude result. Pearson’s r was −0.661 at 30° and +0.076 at 90°. Both linear models included detector-specific baselines. Allowing the height pattern to differ by angle increased in-sample R² from 0.825 to 0.899. This describes model fit to the observed scores.

## Run locally

Use Python 3.12. The analysis was tested with Python 3.12.10 and the versions in [requirements.txt](requirements.txt). From the repository root, create a virtual environment outside the project directory.

```bash
python -m venv ../vehicle-stats-env
```

Activate it with `..\vehicle-stats-env\Scripts\Activate.ps1` in Windows PowerShell or `source ../vehicle-stats-env/bin/activate` on macOS and Linux. Then install the analysis packages.

```bash
python -m pip install -r requirements.txt
```

### Regenerate the project outputs

```bash
python run_all.py
```

The [runner](run_all.py) executes validation, descriptive analysis, hypothesis testing, correlation and regression in order. It regenerates the CSV tables, PNG figures and text summaries in [outputs/](outputs/). The input CSV files stay unchanged.

### Run the notebooks interactively

```bash
python -m pip install jupyterlab ipykernel
python -m jupyter lab
```

Open a notebook from `notebooks/` and run its cells from top to bottom using the project environment. Keep the folder structure intact so the notebooks can locate `data/` and `scripts/`. Notebook calculations display results inline without replacing the saved analysis files.

### Reproducibility

- The weather and time tests use exact permutations. The vehicle-class test uses 99,999 random shuffles within detectors with seed 2026.
- The regression notebook includes supplementary ridge and quantile fits. Its final calculation resamples whole detectors 500 times with seed 2026 and can take longer than the other cells.
- Compare reruns with the [primary results](outputs/hypotheses_primary.csv), [validation checks](outputs/validation.csv) and [regression summary](outputs/regression_summary.txt).

## Limitations

The published summaries support associations. Differences in scenes and object mix may also influence scores. Only four detectors contribute the weather and time comparisons, and related model families may weaken independence. Analysing traffic density and individual errors would require per-image vehicle counts and predictions.

The validation step flags the AMVD YOLOv11 (m) aggregate of 95.1% against a calculated class mean of 95.43%. H5 uses the class scores. A separate YOLOv9 (c) source discrepancy changes the car–truck gap from 5.33 to 5.57 points in a sensitivity check, preserving its direction. The supplied data remain unchanged.

## Author

Ahmad M. · Saint Petersburg State University · Statistical Methods · 2026
