# Solar Panel Efficiency Classifier — End-to-end ML Pipeline

A machine learning pipeline that predicts daily solar panel efficiency (Low / Medium / High) from historical forecasted weather data, enabling a solar energy operator to optimise battery storage on high-efficiency days and schedule maintenance on low-efficiency ones.

---

## Problem Statement

**SolaraTech** manages a fleet of solar panel arrays. Maximising power output requires two things happening at the right time:

- **High-efficiency days** → charge batteries and store surplus energy
- **Low-efficiency days** → take panels offline for cleaning and repair

An AI classifier trained on same-day forecasted weather data can drive this planning automatically, reducing manual decision-making and operational costs.

The task: classify each day's solar panel efficiency as **Low**, **Medium**, or **High** using historical weather and air quality data for Singapore.

---

## Folder Structure

```
.
├── .github
│   └── workflows
│       └── github-actions.yml   # CI: installs deps, runs pipeline
├── data/                        # not committed — place weather.db here
│   └── weather.db
├── src/
│   ├── config.py                # centralised hyperparameter config
│   ├── data_loader.py           # SQLite ingestion
│   ├── preprocessor.py          # cleaning & standardisation
│   ├── feature_engineer.py      # feature creation & selection
│   ├── data_splitter.py         # train/test split
│   ├── model_trainer.py         # model training
│   ├── model_evaluator.py       # metrics & confusion matrix
│   ├── experiment_manager.py    # orchestration & result logging
│   └── main.py                  # entry point
├── experiments/                 # saved JSON experiment results
├── eda.ipynb                    # exploratory data analysis notebook
├── requirements.txt
└── run.sh                       # single-command pipeline runner
```

---

## Setup and Usage

### Prerequisites

```bash
pip install -r requirements.txt
```

Place `weather.db` in the `data/` directory (path configurable in `src/config.py`).

### Run the full pipeline

```bash
./run.sh
# or with a custom experiment label
./run.sh --description "balanced weights, linear SVM"
```

### Run individual stages

```bash
python3 src/data_loader.py
python3 src/preprocessor.py
# etc.
```

### Configuration

All pipeline parameters live in [`src/config.py`](src/config.py):

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `data_path` | `../data/weather.db` | SQLite database path |
| `test_size` | `0.2` | Held-out test fraction |
| `random_state` | `42` | Reproducibility seed |
| `models.*.class_weight` | `balanced` | Handles class imbalance |
| `models.random_forest.n_estimators` | `50` | Number of trees |
| `models.svm.kernel` | `linear` | SVM kernel type |

---

## Pipeline Architecture

Each stage is an independent, importable module. `ExperimentManager` orchestrates them in sequence, logs configuration and metrics to `experiments/`, and prints a results summary.

```
weather.db
    │
    ▼
[DataLoader]  ──  loads raw data from SQLite into a DataFrame
    │
    ▼
[Preprocessor]  ──  cleans nulls, duplicates, type errors, whitespace
    │
    ▼
[FeatureEngineer]  ──  creates/selects 4 predictive features (see below)
    │
    ▼
[DataSplitter]  ──  stratified 80/20 train/test split
    │
    ▼
[ModelTrainer]  ──  trains Logistic Regression, SVM, Random Forest
    │
    ▼
[ModelEvaluator]  ──  confusion matrix + business-aligned metrics
    │
    ▼
[ExperimentManager]  ──  saves JSON results to experiments/
```

---

## Key EDA Findings

> Full analysis with visualisations is in [`eda.ipynb`](eda.ipynb).

### The data is Singapore weather

Temperature range, rainfall pattern, directional region naming (north/south/east/west/central), and high baseline humidity all strongly suggest Singapore. This context shapes feature engineering choices.

### Rainfall — strong predictor, but skewed

- Low rainfall → higher efficiency; above a threshold, efficiency is almost always low
- The distribution is right-skewed: most days have little or no rain
- Continuous rainfall values carry noise; a simpler boolean captures the signal cleanly

**Engineering decision**: replaced all rainfall columns with `mostly_no_rain` (True if daily total < 5 mm)

### Sunshine duration and cloud cover — strongest predictors

Direct physical relationship with sunlight reaching panels. Both are retained as-is.

### Temperature — weak predictor, excluded

Singapore's temperature range is very narrow year-round (~24–34 °C). Modern panels tolerate much wider swings, so small local variations add noise without adding signal.

### Wind — excluded

Wind speed and direction have negligible correlation with efficiency once cloud cover is already in the model.

### Humidity and air pressure — excluded

Humidity is uniformly high in Singapore regardless of weather conditions. Air pressure has no direct physical link to panel output.

### Air quality (PM2.5 / PSI) — excluded

Haze in Singapore is driven by Indonesian land-clearing fires, which tend to occur during drier, lower-rainfall periods — i.e. the same conditions that produce *high* efficiency. The net effect on efficiency is minimal, and it is already proxied by cloud cover and rainfall.

### Seasonality

Monthly groupings reveal a clear seasonal pattern. `month` (extracted from `date`) is included as a feature.

---

## Feature Engineering

### Final feature set

| Feature | Source | Transformation | Rationale |
|---------|--------|---------------|-----------|
| `month` | `date` | Extract integer month | Captures seasonal weather patterns |
| `mostly_no_rain` | `Daily Rainfall Total (mm)` | Boolean: True if < 5 mm | Simplifies skewed rainfall distribution |
| `Sunshine Duration (hrs)` | Raw | None | Strongest direct predictor |
| `Cloud Cover (%)` | Raw | None | Strongest direct predictor |
| `daily_solar_efficiency_encoded` *(target)* | `Daily Solar Panel Efficiency` | Label encoding: low=0, medium=1, high=2 | Classification target |

### Removed features

| Feature | Reason |
|---------|--------|
| `data_ref` | Unique identifier — not predictive |
| Min/Max Temperature | Near-constant in Singapore, adds noise |
| Wet bulb temperature | Suspected sensor errors; redundant with humidity |
| Highest 30/60/120 Min Rainfall | Subsumed by `mostly_no_rain` |
| Min/Max Wind Speed, Wind Direction | Weak predictor once cloud cover is present |
| Relative Humidity (%) | Uniformly high in Singapore; weak predictor |
| Air Pressure (hPa) | No physical link to panel efficiency |
| Dew Point Category | Uniformly high/very high in Singapore |
| All air quality attributes | Minimal marginal impact over weather features |

**Rationale for aggressive feature reduction**: with ~1 500 daily observations, keeping only the most informative features reduces overfitting risk on a small dataset.

---

## Model Selection

Three complementary models were chosen to probe different parts of the hypothesis space:

| Model | Rationale |
|-------|-----------|
| **Logistic Regression** | Linear baseline; efficient, interpretable |
| **SVM (linear kernel)** | Effective margin-based classifier for linear separability |
| **Random Forest** | Ensemble that handles non-linearity and is naturally robust to class imbalance |

All models use `class_weight='balanced'` to compensate for the class imbalance (medium days are ~2× more frequent than high or low).

---

## Evaluation Methodology

Since this is a three-class classification problem, I use the **confusion matrix** as the primary evaluation tool — it exposes the full distribution of errors, not just aggregate accuracy.

### Business-aligned severity tiers

Not all misclassifications are equally costly:

| Misclassification | Severity | Business impact |
|-------------------|----------|-----------------|
| High predicted as Low | **High** | Unnecessary maintenance, missed storage opportunity |
| Low predicted as High | **High** | Grid brought offline when unnecessary |
| Medium predicted as High/Low | Medium | Suboptimal but recoverable planning |
| Low predicted as Medium | Low | Conservative — minor operational inefficiency |

### Tracked metrics

1. **`high_as_high_Rate`** — true positive rate for High efficiency (want this ↑)
2. **`low_as_low_Rate`** — true positive rate for Low efficiency (want this ↑)
3. **`high_as_low_Rate`** — most dangerous misclassification (want this ↓)
4. **`low_as_high_Rate`** — most dangerous misclassification (want this ↓)

---

## Experiment Results

Results are stored as JSON in `experiments/`. Key findings from the tuning progression:

### Default hyperparameters

| Model | high_as_high_Rate | low_as_low_Rate | high_as_low_Rate | low_as_high_Rate |
|-------|:-:|:-:|:-:|:-:|
| Logistic Regression | 40.2% | 73.2% | 13.9% | 2.4% |
| Random Forest | 65.6% | 74.0% | 13.9% | 4.7% |
| SVM (RBF kernel) | 0.0% | 62.2% | 11.5% | 0.0% |

SVM with RBF kernel completely fails on the High class — the non-linear boundary overfits on a small dataset with few features.

### SVM kernel → linear

`high_as_high_Rate`: 0% → **46.7%**; `low_as_low_Rate`: 62.2% → **73.2%**

Linear boundary generalises much better with a small, clean feature set.

### Class weights → balanced (all models)

| Model | high_as_high_Rate | low_as_low_Rate |
|-------|:-:|:-:|
| Logistic Regression | **74.6%** (+28pp) | 73.2% |
| SVM (linear) | **73.0%** (+26pp) | 73.2% |
| Random Forest | 65.6% (unchanged) | 74.0% |

Balanced weighting substantially improves High-class recall for LR and SVM. Random Forest's ensemble mechanism already handles class imbalance inherently.

### Insight: the relationship is more linear than non-linear

The fact that linear SVM and logistic regression both improved dramatically with balanced weights — while Random Forest did not — suggests the feature-to-target relationship is largely linear. This is consistent with the physical intuition: more sunshine → higher efficiency, more rain → lower efficiency.

### Random Forest n_estimators tuning (50 → 100 → 200)

Negligible difference across tree counts. The model has converged; adding trees does not provide additional predictive power on this dataset size.

### Final model performance (balanced weights, linear SVM)

All three models achieve **≥73% true positive rates** on both High and Low efficiency classes, with serious misclassification rates under 14%.

---

## Next Steps

### Feature additions worth exploring

- **Temperature features**: while variation is small, min/max temp could add marginal signal
- **Rainfall timing proxy**: heavy rain at night vs daytime has different efficiency impact. Highest 30/60/120 min rainfall windows might capture this partially
- **Adjusted `mostly_no_rain` threshold**: the 5 mm cutoff was chosen by inspection; cross-validated threshold search may improve it

### Further hyperparameter tuning

- **Logistic Regression**: sweep regularisation strength `C` to reduce `low_as_high_Rate` without sacrificing `high_as_high_Rate`
- **Random Forest**: `max_depth` grid search to find the underfitting/overfitting crossover
- **SVM**: revisit RBF kernel once additional features are added — with more dimensions, the non-linear boundary may generalise better
