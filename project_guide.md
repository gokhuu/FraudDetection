# Production ML Platform: Real-Time Fraud Detection
## A Step-by-Step MLOps Guide for Portfolio Development

---

## Table of Contents
1. [Architecture Overview](#1-architecture-overview)
2. [Project Structure](#2-project-structure)
3. [Phase 1: Data Layer & Feature Engineering](#3-phase-1-data-layer--feature-engineering)
4. [Phase 2: Experiment Tracking & Model Training](#4-phase-2-experiment-tracking--model-training)
5. [Phase 3: Model Serving with FastAPI](#5-phase-3-model-serving-with-fastapi)
6. [Phase 4: Orchestration with Airflow](#6-phase-4-orchestration-with-airflow)
7. [Phase 5: Monitoring with Evidently + Grafana](#7-phase-5-monitoring-with-evidently--grafana)
8. [Phase 6: Automated Retraining Pipeline](#8-phase-6-automated-retraining-pipeline)
9. [Phase 7: Infrastructure as Code](#9-phase-7-infrastructure-as-code)
10. [Phase 8: CI/CD Basics](#10-phase-8-cicd-basics)
11. [Docker Compose for Local Development](#11-docker-compose-for-local-development)
12. [Interview Talking Points by Component](#12-interview-talking-points-by-component)
13. [What I Would Do Differently / Next Steps](#13-what-i-would-do-differently--next-steps)

---

## 1. Architecture Overview

### System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DATA SOURCES                                │
│  Kaggle IEEE-CIS Dataset ──► S3 Raw Bucket (data lake)             │
└───────────────────────────────────┬─────────────────────────────────┘
                                    │
                          ┌─────────▼──────────┐
                          │  Great Expectations │  ← Input validation
                          │  (Data Quality)     │
                          └─────────┬──────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │           FEATURE ENGINEERING               │
              │   PySpark / Pandas + Feast Feature Store    │
              │   (Offline store: S3, Online store: Redis)  │
              └─────────────────────┬──────────────────────┘
                                    │
          ┌─────────────────────────▼──────────────────────────┐
          │                 TRAINING PIPELINE                   │
          │   Airflow DAG ──► SageMaker Training Job           │
          │   LightGBM + SMOTE + MLflow Experiment Tracking    │
          │   Model Registry (MLflow) ──► ECR (Docker image)   │
          └─────────────────────────┬──────────────────────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │              SERVING LAYER                   │
              │   FastAPI (containerized) on AWS Lambda/ECS  │
              │   Redis for low-latency feature lookup       │
              │   SHAP explanations + confidence scores      │
              └─────────────────────┬──────────────────────┘
                                    │
        ┌───────────────────────────▼───────────────────────────┐
        │                 MONITORING LAYER                       │
        │   Evidently AI ──► drift reports ──► PostgreSQL logs  │
        │   Grafana dashboard (live metrics)                     │
        │   CloudWatch alarms ──► Lambda ──► retraining trigger │
        └───────────────────────────────────────────────────────┘
```

### Data Flow (Inference Path)
```
Incoming transaction
      │
      ▼
FastAPI endpoint
      │
      ├── Redis (fetch precomputed features: velocity, behavioral)
      ├── Great Expectations (validate input schema)
      │
      ▼
Feature assembly
      │
      ▼
LightGBM model (loaded from MLflow registry)
      │
      ├── Raw probability score
      ├── Threshold applied (tunable via config)
      ├── SHAP values (top-K features)
      │
      ▼
Response: {prediction, confidence, explanation, request_id}
      │
      ▼
Async log to PostgreSQL (predictions table)
      │
      ▼
Evidently monitors prediction distribution for drift
```

### Design Decision: Why This Architecture?
- **S3 as data lake** separates raw storage from compute, enabling replay of any pipeline step.
- **Feast** decouples feature logic from training and serving — you write feature definitions once and they're consistent across both contexts (eliminates train/serve skew, which is one of the most common real-world ML bugs).
- **MLflow** gives you reproducibility. Every experiment is logged: params, metrics, artifacts, environment. A year from now you can reproduce any run exactly.
- **Separate online/offline stores** (Redis vs S3) is the standard industry pattern: offline for training (batch, high latency ok), online for serving (low latency, current features).
- **Async prediction logging** keeps API latency low while still capturing everything you need for monitoring.

---

## 2. Project Structure

```
fraud-detection-mlops/
│
├── README.md                        # Architecture diagram, setup, usage
├── docker-compose.yml               # Local dev environment
├── Makefile                         # Common commands (make train, make serve, etc.)
├── pyproject.toml                   # Project dependencies + tool config
├── .env.example                     # Template for environment variables
├── .github/
│   └── workflows/
│       ├── ci.yml                   # Lint, test, build on PR
│       └── deploy.yml               # Deploy on merge to main
│
├── infrastructure/                  # Terraform IaC
│   ├── main.tf
│   ├── variables.tf
│   ├── outputs.tf
│   └── modules/
│       ├── s3/
│       ├── sagemaker/
│       ├── lambda/
│       └── rds/
│
├── src/                             # Main Python package
│   └── fraud_detection/
│       ├── __init__.py
│       ├── config.py                # Pydantic settings, env var loading
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── ingestion.py         # S3 download, schema enforcement
│       │   ├── validation.py        # Great Expectations suite
│       │   └── preprocessing.py    # Cleaning, type casting
│       │
│       ├── features/
│       │   ├── __init__.py
│       │   ├── definitions.py      # Feast FeatureView definitions
│       │   ├── engineering.py      # Feature transformation logic
│       │   ├── aggregations.py     # Velocity features, rolling windows
│       │   └── store.py            # Feast store client wrapper
│       │
│       ├── training/
│       │   ├── __init__.py
│       │   ├── dataset.py          # Training set assembly
│       │   ├── model.py            # LightGBM wrapper + SMOTE
│       │   ├── evaluate.py         # AUC-PR, F1, threshold analysis
│       │   ├── explain.py          # SHAP value computation
│       │   └── train.py            # Main training entrypoint (MLflow)
│       │
│       ├── serving/
│       │   ├── __init__.py
│       │   ├── app.py              # FastAPI application
│       │   ├── schemas.py          # Pydantic request/response models
│       │   ├── predictor.py        # Model loading + inference logic
│       │   ├── threshold.py        # Threshold management
│       │   └── middleware.py       # Logging, auth, rate limiting
│       │
│       └── monitoring/
│           ├── __init__.py
│           ├── drift.py            # Evidently drift detection
│           ├── metrics.py          # Performance metric computation
│           └── alerts.py           # CloudWatch / SNS alert triggers
│
├── airflow/
│   ├── dags/
│   │   ├── ingestion_dag.py
│   │   ├── training_dag.py
│   │   └── monitoring_dag.py
│   └── plugins/
│
├── tests/
│   ├── unit/
│   │   ├── test_features.py
│   │   ├── test_model.py
│   │   └── test_serving.py
│   └── integration/
│       ├── test_pipeline.py
│       └── test_api.py
│
├── notebooks/                       # EDA only — not production code
│   ├── 01_eda.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_model_exploration.ipynb
│
├── configs/
│   ├── model_config.yaml           # Hyperparameters, feature lists
│   ├── ge_suite.json               # Great Expectations checkpoint
│   └── grafana_dashboard.json      # Grafana dashboard export
│
└── scripts/
    ├── setup_feast.py
    ├── bootstrap_db.py
    └── load_sample_data.py
```

### Design Decision: `src/` layout
Using `src/fraud_detection/` (the "src layout") rather than a flat structure forces you to install the package to use it, which catches import errors early and mirrors how real packages are deployed. It's a signal of engineering maturity interviewers notice.

### Design Decision: Notebooks vs. `src/`
Notebooks go in `notebooks/` and are for exploration only. All production logic lives in `src/`. This is a hard rule — it prevents the "notebook spaghetti" anti-pattern common in DS portfolios.

---

## 3. Phase 1: Data Layer & Feature Engineering

### 3.1 Configuration with Pydantic Settings

**`src/fraud_detection/config.py`**
```python
from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path

class Settings(BaseSettings):
    # AWS
    aws_region: str = "us-west-2"
    s3_raw_bucket: str
    s3_processed_bucket: str
    s3_model_artifacts_bucket: str

    # Database
    postgres_url: str
    redis_host: str = "localhost"
    redis_port: int = 6379

    # MLflow
    mlflow_tracking_uri: str
    mlflow_experiment_name: str = "fraud-detection"

    # Model serving
    model_name: str = "fraud-lgbm"
    model_stage: str = "Production"
    prediction_threshold: float = 0.5
    shap_top_k_features: int = 10

    # Feature store
    feast_repo_path: str = "./feature_repo"

    class Config:
        env_file = ".env"
        case_sensitive = False

@lru_cache()
def get_settings() -> Settings:
    return Settings()
```

**Design Decision:** Pydantic Settings gives you type validation, `.env` file support, and environment variable overrides in one place. The `@lru_cache` means you only parse settings once per process. In interviews, contrast this with the anti-pattern of scattered `os.getenv()` calls throughout the codebase.

---

### 3.2 Data Ingestion & Validation

**`src/fraud_detection/data/validation.py`**
```python
import great_expectations as ge
from great_expectations.core import ExpectationSuite
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def build_transaction_suite() -> ExpectationSuite:
    """
    Define expectations for the IEEE-CIS transaction dataset.
    These act as a contract between data producers and consumers.
    """
    context = ge.get_context()
    suite = context.create_expectation_suite(
        "transaction_suite", overwrite_existing=True
    )

    # Column presence
    suite.add_expectation(ge.expectations.ExpectTableColumnsToMatchOrderedList(
        column_list=["TransactionID", "isFraud", "TransactionDT",
                     "TransactionAmt", "ProductCD", "card1", "addr1", "addr2"]
    ))

    # No nulls in critical columns
    for col in ["TransactionID", "TransactionDT", "TransactionAmt"]:
        suite.add_expectation(ge.expectations.ExpectColumnValuesToNotBeNull(
            column=col
        ))

    # Transaction amount must be positive
    suite.add_expectation(ge.expectations.ExpectColumnValuesToBeBetween(
        column="TransactionAmt", min_value=0.0, max_value=50000.0
    ))

    # TransactionDT is a Unix offset, should be reasonable
    suite.add_expectation(ge.expectations.ExpectColumnValuesToBeBetween(
        column="TransactionDT", min_value=0, max_value=15_000_000
    ))

    # Label is binary
    suite.add_expectation(ge.expectations.ExpectColumnValuesToBeIn(
        column="isFraud", value_set=[0, 1]
    ))

    return suite


def validate_dataframe(df: pd.DataFrame, suite_name: str = "transaction_suite") -> dict:
    """
    Run GE validation and return results. Raises on critical failures.
    """
    ge_df = ge.from_pandas(df)
    context = ge.get_context()
    suite = context.get_expectation_suite(suite_name)
    results = ge_df.validate(expectation_suite=suite, result_format="SUMMARY")

    if not results["success"]:
        failing = [r for r in results.results if not r.success]
        critical = [r for r in failing
                    if r.expectation_config.expectation_type
                    in ["expect_table_columns_to_match_ordered_list",
                        "expect_column_values_to_not_be_null"]]
        if critical:
            raise ValueError(
                f"Critical data validation failures: "
                f"{[r.expectation_config.expectation_type for r in critical]}"
            )
        logger.warning(f"{len(failing)} non-critical validation failures")

    return results.to_json_dict()
```

**Design Decision:** GE validates *contracts*, not just types. You're defining what the data *should* look like based on business rules. In production, this catches upstream data pipeline failures before they silently corrupt your model's inputs. The distinction between critical (pipeline-halting) and non-critical (logged warning) failures is important — not everything warrants a hard stop.

---

### 3.3 Feature Engineering

**`src/fraud_detection/features/engineering.py`**
```python
import pandas as pd
import numpy as np
from typing import Tuple

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    TransactionDT is seconds elapsed from a reference point.
    We can extract meaningful time-of-day and day-of-week signals.
    """
    df = df.copy()
    df["hour_of_day"] = (df["TransactionDT"] // 3600) % 24
    df["day_of_week"] = (df["TransactionDT"] // (3600 * 24)) % 7
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_late_night"] = df["hour_of_day"].isin(range(0, 6)).astype(int)
    return df


def create_card_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Card-level aggregation features.
    These capture behavioral patterns per card across the transaction history.
    """
    df = df.copy()

    # Transaction amount relative to card's typical amount
    card_stats = df.groupby("card1")["TransactionAmt"].agg(
        card_mean_amt="mean",
        card_std_amt="std",
        card_max_amt="max",
        card_tx_count="count"
    ).reset_index()

    df = df.merge(card_stats, on="card1", how="left")

    # Z-score of current transaction vs card history
    df["amt_zscore_vs_card"] = (
        (df["TransactionAmt"] - df["card_mean_amt"]) /
        (df["card_std_amt"] + 1e-8)  # avoid div-by-zero
    )

    # Flag unusually large transactions for this card
    df["is_high_amt_for_card"] = (
        df["TransactionAmt"] > df["card_mean_amt"] + 2 * df["card_std_amt"]
    ).astype(int)

    return df


def create_velocity_features(
    df: pd.DataFrame,
    windows: list = [1, 6, 24]  # hours
) -> pd.DataFrame:
    """
    Velocity features: how many transactions / total amount within rolling windows.

    IMPORTANT: This must be computed with strict temporal ordering to prevent leakage.
    Sort by TransactionDT first. For each transaction, only look backward.

    In production (serving), these would be precomputed and stored in Redis.
    In training, we simulate them from the full historical dataset.
    """
    df = df.sort_values("TransactionDT").copy()

    for window_hours in windows:
        window_seconds = window_hours * 3600
        col_count = f"tx_count_{window_hours}h"
        col_amt = f"tx_amt_{window_hours}h"

        counts = []
        amounts = []

        for idx, row in df.iterrows():
            card = row["card1"]
            current_time = row["TransactionDT"]
            window_start = current_time - window_seconds

            # Look at all PRIOR transactions for this card in the window
            mask = (
                (df["card1"] == card) &
                (df["TransactionDT"] >= window_start) &
                (df["TransactionDT"] < current_time)
            )
            prior_txns = df[mask]
            counts.append(len(prior_txns))
            amounts.append(prior_txns["TransactionAmt"].sum())

        df[col_count] = counts
        df[col_amt] = amounts

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    LightGBM handles categorical natively, but we need consistent integer encoding.
    Store the encoding map for use at serving time.
    """
    df = df.copy()
    cat_cols = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]

    encoding_maps = {}
    for col in cat_cols:
        if col in df.columns:
            # Use category dtype — LightGBM reads this directly
            df[col] = df[col].astype("category")
            encoding_maps[col] = dict(enumerate(df[col].cat.categories))

    return df, encoding_maps
```

**Design Decision: Velocity features and temporal leakage**
The comment in `create_velocity_features` is something you should be ready to discuss in depth. If you compute velocity features naively (e.g., using groupby on the full dataset without temporal constraints), you'll include *future* information in the feature for any given row. The model will appear to perform extremely well in validation but fail in production. Always sort by time and use strictly-backward-looking windows. This is one of the most common and costly bugs in fraud detection ML.

**Design Decision: Velocity features in production**
In training, you simulate velocity by scanning history. In production, Redis holds a precomputed rolling count per card ID that gets updated after every transaction. This is why the online/offline feature store split matters — you can't run a full DataFrame scan at inference time.

---

### 3.4 Feast Feature Store Setup

**`feature_repo/features.py`**
```python
from feast import (
    Entity, Feature, FeatureView, FileSource, ValueType, RedisOnlineStoreConfig
)
from feast.types import Float32, Int64, String
from datetime import timedelta

# Define the entity (what we're computing features for)
card_entity = Entity(
    name="card_id",
    value_type=ValueType.INT64,
    description="Credit card identifier (card1 field)"
)

# Offline source (S3 parquet files generated by your feature pipeline)
card_features_source = FileSource(
    path="s3://your-bucket/features/card_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp"
)

# FeatureView: a named, versioned set of features for an entity
card_velocity_features = FeatureView(
    name="card_velocity",
    entities=["card_id"],
    ttl=timedelta(days=1),  # how long online store retains features
    features=[
        Feature(name="tx_count_1h",  dtype=Int64),
        Feature(name="tx_count_6h",  dtype=Int64),
        Feature(name="tx_count_24h", dtype=Int64),
        Feature(name="tx_amt_1h",    dtype=Float32),
        Feature(name="tx_amt_6h",    dtype=Float32),
        Feature(name="tx_amt_24h",   dtype=Float32),
        Feature(name="card_mean_amt",dtype=Float32),
        Feature(name="card_std_amt", dtype=Float32),
        Feature(name="card_tx_count",dtype=Int64),
    ],
    source=card_features_source,
)
```

**Design Decision: Why Feast?**
The critical problem Feast solves is **training/serving skew** — when the features used during training differ from those computed at serving time (due to different code paths, different data sources, or timing differences). Feast provides a single definition that's used for both point-in-time correct historical retrieval (training) and low-latency online retrieval (serving). You can tell interviewers: "Feast isn't always necessary for small projects, but I included it because it's the right pattern for anything that needs to scale, and I wanted to reason carefully about skew from the start."

---

## 4. Phase 2: Experiment Tracking & Model Training

### 4.1 Handling Class Imbalance

**`src/fraud_detection/training/model.py`**
```python
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from typing import Optional, Dict, Any, Tuple
import mlflow
import mlflow.lightgbm

class FraudDetectionModel:
    """
    LightGBM-based fraud classifier with class imbalance handling.

    Imbalance strategy (layered approach):
    1. scale_pos_weight: tells LightGBM to weight the minority class
       in the loss function. Set to ~(neg_count / pos_count).
    2. SMOTE on training fold only: oversamples minority class
       synthetically. CRITICAL: apply SMOTE inside CV folds, never
       to the entire training set before splitting, which leaks.
    3. Threshold tuning: don't accept 0.5 as default. Choose threshold
       based on cost matrix (FP cost vs FN cost).
    """

    DEFAULT_PARAMS = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "random_state": 42,
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = None
        self.feature_names = None

    def compute_class_weight(self, y: pd.Series) -> float:
        """
        scale_pos_weight = count(negative) / count(positive)
        For ~3.5% fraud rate: ~(96.5 / 3.5) ≈ 27.6
        """
        neg = (y == 0).sum()
        pos = (y == 1).sum()
        weight = neg / pos
        return round(weight, 2)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        apply_smote: bool = True,
        log_to_mlflow: bool = True
    ) -> "FraudDetectionModel":
        """
        Train with optional SMOTE and early stopping.
        """
        self.feature_names = list(X_train.columns)

        if apply_smote:
            # Apply SMOTE to training data only
            # Preserve categorical columns — SMOTE only on numeric
            numeric_cols = X_train.select_dtypes(include=[np.number]).columns
            sm = SMOTE(
                sampling_strategy=0.3,  # upsample minority to 30% of majority
                random_state=42,
                k_neighbors=5
            )
            X_resampled_num, y_resampled = sm.fit_resample(
                X_train[numeric_cols], y_train
            )
            # Reattach non-numeric columns (they get dropped by SMOTE)
            # In practice, handle this more carefully per your feature set
            X_train_fit = pd.DataFrame(X_resampled_num, columns=numeric_cols)
        else:
            X_train_fit = X_train
            y_resampled = y_train

        # Set class weight on the (post-SMOTE if used) distribution
        self.params["scale_pos_weight"] = self.compute_class_weight(y_resampled)

        callbacks = [
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=100)
        ]

        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(
            X_train_fit, y_resampled,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )

        if log_to_mlflow:
            mlflow.lightgbm.log_model(self.model, artifact_path="model")
            mlflow.log_params(self.params)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
```

**Design Decision: Why layered imbalance handling?**
Each technique addresses imbalance at a different level:
- `scale_pos_weight` adjusts the *loss function*, so gradient updates favor the minority class.
- SMOTE creates *synthetic minority samples*, giving the model more varied examples to learn from.
- Threshold tuning adjusts the *decision boundary* post-training.

Using all three is slightly redundant — in a real production system you'd tune which combination works best. But for a portfolio project, demonstrating you know about all three and can explain the tradeoffs is more valuable than picking one.

**The SMOTE leakage point is interview gold.** Applying SMOTE before your train/val split means synthetic samples based on validation data contaminate training. Always apply inside the fold.

---

### 4.2 Evaluation — The Right Metrics

**`src/fraud_detection/training/evaluate.py`**
```python
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score, confusion_matrix
)
import mlflow
import matplotlib.pyplot as plt
from typing import Dict

def evaluate_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fp: float = 1.0,    # cost of flagging a legitimate transaction
    cost_fn: float = 50.0,   # cost of missing a fraudulent transaction
) -> Dict:
    """
    Comprehensive evaluation focused on metrics relevant to fraud detection.

    Why NOT accuracy?
    With 96.5% legitimate transactions, a model that predicts "not fraud"
    for everything scores 96.5% accuracy. It's meaningless.

    Why AUC-PR (Average Precision) over AUC-ROC?
    AUC-ROC is misleading with severe class imbalance — a high ROC score
    can hide poor minority class performance. AUC-PR focuses on the
    precision/recall tradeoff for the positive class only, which is what
    we care about in fraud detection.
    """
    # Threshold-independent metrics
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)

    # Compute full PR curve for threshold analysis
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    # Find optimal threshold by cost matrix
    # Total cost = FP_cost * FP_count + FN_cost * FN_count
    optimal_threshold, min_cost = find_optimal_threshold(
        y_true, y_prob, precisions, recalls, thresholds,
        cost_fp=cost_fp, cost_fn=cost_fn
    )

    # Threshold-dependent metrics at optimal threshold
    y_pred = (y_prob >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "optimal_threshold": round(optimal_threshold, 4),
        "precision_at_threshold": round(precision_score(y_true, y_pred), 4),
        "recall_at_threshold": round(recall_score(y_true, y_pred), 4),
        "f1_at_threshold": round(f1_score(y_true, y_pred), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "estimated_total_cost": round(fp * cost_fp + fn * cost_fn, 2),
        "fraud_catch_rate": round(tp / (tp + fn), 4),  # recall, alias for business clarity
    }

    # Also report precision at fixed recall thresholds (common business requirement)
    for target_recall in [0.7, 0.8, 0.9]:
        precision_at_recall = get_precision_at_recall(
            precisions, recalls, target_recall
        )
        metrics[f"precision_at_{int(target_recall*100)}pct_recall"] = round(
            precision_at_recall, 4
        )

    return metrics


def find_optimal_threshold(
    y_true, y_prob, precisions, recalls, thresholds,
    cost_fp: float, cost_fn: float
) -> tuple:
    min_cost = float("inf")
    optimal_threshold = 0.5

    for i, threshold in enumerate(thresholds):
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = fp * cost_fp + fn * cost_fn
        if cost < min_cost:
            min_cost = cost
            optimal_threshold = threshold

    return optimal_threshold, min_cost


def get_precision_at_recall(precisions, recalls, target_recall: float) -> float:
    # Find the highest precision achievable at or above target recall
    valid = precisions[recalls >= target_recall]
    return valid.max() if len(valid) > 0 else 0.0


def log_evaluation_to_mlflow(metrics: Dict, run_id: str = None):
    """Log all metrics and generate PR curve artifact."""
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(key, value)
```

**Design Decision: Cost-matrix threshold tuning**
This is where ML meets business. The right threshold depends on *your* cost of a false positive (customer friction, operational cost of review) vs. false negative (fraud loss). By exposing `cost_fp` and `cost_fn` as parameters and baking the threshold into your serving config, you can adjust business sensitivity without retraining. This is a very interview-friendly design to explain.

---

### 4.3 Main Training Script with MLflow

**`src/fraud_detection/training/train.py`**
```python
import mlflow
import mlflow.lightgbm
import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split

from fraud_detection.config import get_settings
from fraud_detection.data.ingestion import load_from_s3
from fraud_detection.features.engineering import (
    create_time_features, create_card_features,
    create_velocity_features, encode_categoricals
)
from fraud_detection.training.model import FraudDetectionModel
from fraud_detection.training.evaluate import evaluate_model, log_evaluation_to_mlflow
from fraud_detection.training.explain import compute_shap_summary

logger = logging.getLogger(__name__)
settings = get_settings()


def run_training(config_path: str = "configs/model_config.yaml") -> str:
    """
    Full training pipeline. Returns the MLflow run_id.

    Splitting strategy: time-based split (not random).
    We split by TransactionDT so validation represents future transactions
    relative to training — this mirrors the actual deployment scenario.
    Random splits would allow future information into training, overstating
    performance.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info(f"Started MLflow run: {run_id}")

        # Log config for full reproducibility
        mlflow.log_artifact(config_path)
        mlflow.log_params(config.get("model_params", {}))
        mlflow.log_param("config_path", config_path)

        # --- Data Loading ---
        logger.info("Loading data from S3...")
        transactions = load_from_s3(settings.s3_processed_bucket, "transactions.parquet")
        identity = load_from_s3(settings.s3_processed_bucket, "identity.parquet")
        df = transactions.merge(identity, on="TransactionID", how="left")

        # --- Feature Engineering ---
        logger.info("Engineering features...")
        df = create_time_features(df)
        df = create_card_features(df)
        df = create_velocity_features(df, windows=[1, 6, 24])
        df, encoding_maps = encode_categoricals(df)
        mlflow.log_dict(encoding_maps, "encoding_maps.json")

        # --- Time-based train/val split ---
        df_sorted = df.sort_values("TransactionDT")
        split_idx = int(len(df_sorted) * 0.8)
        train_df = df_sorted.iloc[:split_idx]
        val_df = df_sorted.iloc[split_idx:]

        feature_cols = config["feature_columns"]
        target_col = "isFraud"

        X_train, y_train = train_df[feature_cols], train_df[target_col]
        X_val, y_val = val_df[feature_cols], val_df[target_col]

        logger.info(
            f"Train size: {len(X_train)}, fraud rate: {y_train.mean():.3%}\n"
            f"Val size:   {len(X_val)}, fraud rate: {y_val.mean():.3%}"
        )
        mlflow.log_params({
            "train_size": len(X_train),
            "val_size": len(X_val),
            "train_fraud_rate": round(y_train.mean(), 4),
            "val_fraud_rate": round(y_val.mean(), 4),
            "split_strategy": "temporal_80_20",
        })

        # --- Training ---
        logger.info("Training model...")
        model = FraudDetectionModel(params=config.get("model_params"))
        model.fit(
            X_train, y_train, X_val, y_val,
            apply_smote=config.get("apply_smote", True),
            log_to_mlflow=True
        )

        # --- Evaluation ---
        y_prob = model.predict_proba(X_val)
        metrics = evaluate_model(
            y_val.values, y_prob,
            cost_fp=config.get("cost_fp", 1.0),
            cost_fn=config.get("cost_fn", 50.0),
        )
        log_evaluation_to_mlflow(metrics)
        logger.info(f"Validation metrics: {metrics}")

        # --- SHAP Summary ---
        shap_artifact = compute_shap_summary(model.model, X_val.sample(1000))
        mlflow.log_artifact(shap_artifact, "shap_summary.png")

        # --- Register model if performance meets threshold ---
        min_auprc = config.get("min_auprc_for_registration", 0.60)
        if metrics["auprc"] >= min_auprc:
            model_uri = f"runs:/{run_id}/model"
            registered = mlflow.register_model(
                model_uri=model_uri,
                name=settings.model_name
            )
            logger.info(
                f"Model registered: {settings.model_name} v{registered.version}"
            )
            mlflow.set_tag("registered", "true")
        else:
            logger.warning(
                f"AUPRC {metrics['auprc']} below threshold {min_auprc}. "
                "Model not registered."
            )
            mlflow.set_tag("registered", "false")

        return run_id


if __name__ == "__main__":
    run_training()
```

**Design Decision: Time-based splits**
This is critical for time-series-adjacent data like transactions. Fraud patterns evolve: if you use a random split, your training data contains transactions from *after* your validation data, giving the model information it couldn't have in production. Always split temporally. This is a point that immediately distinguishes senior-level ML thinking.

**Design Decision: Automated registration gate**
Only register the model if it clears a minimum metric threshold. This prevents a bad training run (e.g., due to a data issue) from automatically deploying. In production, you'd add a human approval step (MLflow's model approval workflow) before moving to `Production` stage.

---

## 5. Phase 3: Model Serving with FastAPI

### 5.1 Pydantic Schemas

**`src/fraud_detection/serving/schemas.py`**
```python
from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, List
import uuid

class TransactionRequest(BaseModel):
    transaction_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    transaction_amt: float = Field(..., gt=0, le=50000)
    product_cd: str
    card1: int
    card4: Optional[str] = None
    card6: Optional[str] = None
    addr1: Optional[float] = None
    addr2: Optional[float] = None
    p_emaildomain: Optional[str] = None
    r_emaildomain: Optional[str] = None
    transaction_dt: int  # seconds offset

    @validator("transaction_amt")
    def amount_must_be_reasonable(cls, v):
        if v <= 0:
            raise ValueError("Transaction amount must be positive")
        return round(v, 2)

    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "txn-abc123",
                "transaction_amt": 149.50,
                "product_cd": "W",
                "card1": 13926,
                "transaction_dt": 86400
            }
        }


class SHAPExplanation(BaseModel):
    feature_name: str
    feature_value: float
    shap_value: float
    direction: str  # "increases_fraud_risk" | "decreases_fraud_risk"


class PredictionResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    confidence_score: float  # distance from decision threshold
    decision_threshold: float
    top_risk_factors: List[SHAPExplanation]
    model_version: str
    latency_ms: float
```

---

### 5.2 Predictor

**`src/fraud_detection/serving/predictor.py`**
```python
import mlflow.lightgbm
import numpy as np
import pandas as pd
import shap
import redis
import json
import logging
from typing import Dict, List, Tuple
from functools import lru_cache

from fraud_detection.config import get_settings
from fraud_detection.serving.schemas import TransactionRequest, SHAPExplanation

logger = logging.getLogger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def load_model():
    """
    Load model from MLflow registry at startup.
    @lru_cache ensures we load once per process, not on every request.
    """
    model_uri = f"models:/{settings.model_name}/{settings.model_stage}"
    logger.info(f"Loading model from {model_uri}")
    model = mlflow.lightgbm.load_model(model_uri)
    # Pre-build SHAP explainer at load time (expensive to initialize)
    explainer = shap.TreeExplainer(model)
    return model, explainer


def get_redis_features(card_id: int, redis_client) -> Dict:
    """
    Retrieve precomputed velocity features from Redis.
    Key pattern: card_features:{card_id}
    """
    key = f"card_features:{card_id}"
    raw = redis_client.get(key)
    if raw:
        return json.loads(raw)
    # Fallback: return neutral defaults if card not in Redis
    # (e.g., new card, first transaction)
    logger.warning(f"No Redis features for card {card_id}, using defaults")
    return {
        "tx_count_1h": 0, "tx_count_6h": 0, "tx_count_24h": 0,
        "tx_amt_1h": 0.0, "tx_amt_6h": 0.0, "tx_amt_24h": 0.0,
        "card_mean_amt": 0.0, "card_std_amt": 0.0, "card_tx_count": 0
    }


def assemble_features(
    request: TransactionRequest,
    redis_features: Dict,
    feature_order: List[str]
) -> pd.DataFrame:
    """
    Combine request fields + Redis features into model input.
    feature_order must exactly match the order used during training.
    """
    raw_features = {
        "TransactionAmt": request.transaction_amt,
        "ProductCD": request.product_cd,
        "card1": request.card1,
        "card4": request.card4,
        "addr1": request.addr1,
        "addr2": request.addr2,
        "P_emaildomain": request.p_emaildomain,
        "hour_of_day": (request.transaction_dt // 3600) % 24,
        "day_of_week": (request.transaction_dt // (3600 * 24)) % 7,
        "is_weekend": int((request.transaction_dt // (3600 * 24)) % 7 in [5, 6]),
        **redis_features
    }

    # Z-score of this transaction vs card history
    card_mean = redis_features.get("card_mean_amt", 0)
    card_std = redis_features.get("card_std_amt", 1)
    raw_features["amt_zscore_vs_card"] = (
        (request.transaction_amt - card_mean) / (card_std + 1e-8)
    )
    raw_features["is_high_amt_for_card"] = int(
        request.transaction_amt > card_mean + 2 * card_std
    )

    return pd.DataFrame([raw_features])[feature_order]


def generate_shap_explanation(
    explainer,
    X: pd.DataFrame,
    top_k: int = 10
) -> List[SHAPExplanation]:
    """
    Compute SHAP values and return top-K features by absolute impact.
    """
    shap_values = explainer.shap_values(X)[0]  # shape: (1, n_features)
    feature_names = X.columns.tolist()
    feature_values = X.iloc[0].tolist()

    contributions = list(zip(feature_names, feature_values, shap_values[0]))
    # Sort by absolute SHAP value
    contributions.sort(key=lambda x: abs(x[2]), reverse=True)

    explanations = []
    for name, value, shap_val in contributions[:top_k]:
        explanations.append(SHAPExplanation(
            feature_name=name,
            feature_value=float(value),
            shap_value=round(float(shap_val), 4),
            direction="increases_fraud_risk" if shap_val > 0 else "decreases_fraud_risk"
        ))

    return explanations
```

**Design Decision: SHAP at serving time**
SHAP TreeExplainer is fast for tree models (O(TLD) where T=trees, L=leaves, D=depth — typically <10ms for LightGBM). The key optimization is initializing the `TreeExplainer` once at model load time, not on every request. For high-throughput systems, you'd batch SHAP computation or compute it asynchronously. For this project, synchronous SHAP on each request is fine and demonstrates the concept.

---

### 5.3 FastAPI Application

**`src/fraud_detection/serving/app.py`**
```python
import time
import logging
import asyncio
import redis
import asyncpg
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware

from fraud_detection.config import get_settings
from fraud_detection.serving.schemas import TransactionRequest, PredictionResponse
from fraud_detection.serving.predictor import (
    load_model, get_redis_features, assemble_features, generate_shap_explanation
)

logger = logging.getLogger(__name__)
settings = get_settings()

# State holders initialized at startup
app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load resources at startup, release at shutdown.
    FastAPI lifespan replaces deprecated on_event decorators.
    """
    logger.info("Starting up: loading model and connections...")
    app_state["model"], app_state["explainer"] = load_model()
    app_state["redis"] = redis.Redis(
        host=settings.redis_host, port=settings.redis_port, decode_responses=True
    )
    app_state["db"] = await asyncpg.create_pool(settings.postgres_url)
    app_state["feature_order"] = _load_feature_order()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down...")
    await app_state["db"].close()
    app_state["redis"].close()


def _load_feature_order():
    """Load the canonical feature order from config or MLflow artifact."""
    import yaml
    with open("configs/model_config.yaml") as f:
        return yaml.safe_load(f)["feature_columns"]


app = FastAPI(
    title="Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Liveness probe for container orchestration."""
    return {"status": "healthy", "model_stage": settings.model_stage}


@app.get("/ready")
async def ready():
    """Readiness probe: confirms model is loaded."""
    if "model" not in app_state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TransactionRequest):
    start_time = time.time()

    try:
        # 1. Get online features from Redis
        redis_features = get_redis_features(request.card1, app_state["redis"])

        # 2. Assemble feature vector
        X = assemble_features(
            request, redis_features, app_state["feature_order"]
        )

        # 3. Score
        model = app_state["model"]
        explainer = app_state["explainer"]

        fraud_prob = float(model.predict_proba(X)[0, 1])
        threshold = settings.prediction_threshold
        is_fraud = fraud_prob >= threshold
        confidence = abs(fraud_prob - threshold)  # distance from boundary

        # 4. SHAP explanation
        top_factors = generate_shap_explanation(
            explainer, X, top_k=settings.shap_top_k_features
        )

        # 5. Get model version
        import mlflow
        model_info = mlflow.get_model_version(
            name=settings.model_name, version="latest"
        )

        latency_ms = (time.time() - start_time) * 1000
        response = PredictionResponse(
            transaction_id=request.transaction_id,
            is_fraud=is_fraud,
            fraud_probability=round(fraud_prob, 4),
            confidence_score=round(confidence, 4),
            decision_threshold=threshold,
            top_risk_factors=top_factors,
            model_version=getattr(model_info, "version", "unknown"),
            latency_ms=round(latency_ms, 2)
        )

        # 6. Async log to DB (don't block the response)
        asyncio.create_task(
            _log_prediction(request, response, app_state["db"])
        )

        return response

    except Exception as e:
        logger.exception(f"Prediction error for {request.transaction_id}: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


async def _log_prediction(
    request: TransactionRequest,
    response: PredictionResponse,
    db_pool
):
    """
    Async DB write — called as a background task so API response
    is not blocked by database I/O.
    """
    try:
        async with db_pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO predictions
                    (transaction_id, transaction_amt, card1,
                     fraud_probability, is_fraud, model_version, latency_ms, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, NOW())
            """,
                request.transaction_id,
                request.transaction_amt,
                request.card1,
                response.fraud_probability,
                response.is_fraud,
                response.model_version,
                response.latency_ms
            )
    except Exception as e:
        logger.error(f"Failed to log prediction {request.transaction_id}: {e}")
```

**Design Decision: Async prediction logging**
The database write is non-critical to the response. Using `asyncio.create_task()` means the API returns as soon as the prediction is computed, and the DB write happens in the background. This keeps p99 latency low. The tradeoff is that if the process crashes before the write completes, you lose that log entry — acceptable for monitoring purposes, not acceptable for financial ledger systems.

**Design Decision: Health vs. Readiness probes**
`/health` checks if the process is alive. `/ready` checks if the model is loaded and the service can handle requests. Kubernetes uses both: if `/ready` fails, it stops routing traffic to the pod but doesn't kill it (useful during model loading). This is production ops knowledge that interviewers appreciate seeing.

---

## 6. Phase 4: Orchestration with Airflow

### 6.1 Training DAG

**`airflow/dags/training_dag.py`**
```python
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.amazon.aws.operators.sagemaker import SageMakerTrainingOperator
from airflow.utils.trigger_rule import TriggerRule

default_args = {
    "owner": "ml-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["ml-alerts@yourcompany.com"],
}

with DAG(
    dag_id="fraud_model_training",
    default_args=default_args,
    description="Weekly fraud model retraining pipeline",
    schedule_interval="0 2 * * 1",  # Every Monday at 2am
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["fraud", "training", "mlops"],
) as dag:

    # Task 1: Validate incoming data quality
    validate_data = PythonOperator(
        task_id="validate_data_quality",
        python_callable=run_data_validation,
        op_kwargs={"date": "{{ ds }}"}
    )

    # Task 2: Run feature engineering and write to feature store
    run_feature_engineering = BashOperator(
        task_id="run_feature_engineering",
        bash_command="python -m fraud_detection.features.engineering --date {{ ds }}"
    )

    # Task 3: Materialize features to online store (Redis)
    materialize_features = BashOperator(
        task_id="materialize_online_features",
        bash_command="feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)"
    )

    # Task 4: Launch SageMaker training job
    # SageMaker is used because it: handles compute provisioning,
    # auto-terminates on completion (cost-effective), and integrates
    # with S3/ECR natively
    train_model = SageMakerTrainingOperator(
        task_id="train_model",
        config={
            "TrainingJobName": "fraud-lgbm-{{ ds_nodash }}",
            "AlgorithmSpecification": {
                "TrainingImage": "{{ var.value.ecr_training_image }}",
                "TrainingInputMode": "File"
            },
            "InputDataConfig": [{
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3Uri": "s3://{{ var.value.s3_bucket }}/processed/{{ ds }}/",
                        "S3DataType": "S3Prefix"
                    }
                }
            }],
            "OutputDataConfig": {
                "S3OutputPath": "s3://{{ var.value.s3_bucket }}/models/{{ ds }}/"
            },
            "ResourceConfig": {
                "InstanceType": "ml.m5.2xlarge",
                "InstanceCount": 1,
                "VolumeSizeInGB": 30
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": 3600}
        }
    )

    # Task 5: Run evaluation and decide whether to promote
    evaluate_and_gate = PythonOperator(
        task_id="evaluate_and_promote",
        python_callable=evaluate_and_promote_model,
        op_kwargs={"run_date": "{{ ds }}"}
    )

    # Task 6: Update serving layer (only runs if promotion succeeds)
    notify_success = PythonOperator(
        task_id="notify_success",
        python_callable=send_slack_notification,
        trigger_rule=TriggerRule.ALL_SUCCESS
    )

    notify_failure = PythonOperator(
        task_id="notify_failure",
        python_callable=send_failure_alert,
        trigger_rule=TriggerRule.ONE_FAILED
    )

    # DAG dependency chain
    validate_data >> run_feature_engineering >> materialize_features
    materialize_features >> train_model >> evaluate_and_gate
    evaluate_and_gate >> [notify_success, notify_failure]
```

**Design Decision: Why Airflow over simpler schedulers (cron, Lambda)?**
Airflow gives you: dependency management between tasks, retry logic, backfill capability, a UI for monitoring DAG runs, and sensor-based triggering. For a weekly retraining pipeline with 5+ steps, cron becomes unmanageable. A Lambda function can't handle the statefulness. Airflow is the industry standard for ML pipelines at this complexity. That said, you should be able to say in interviews: "For simpler pipelines, I'd evaluate AWS Step Functions or Prefect — Airflow has operational overhead that's only worthwhile at scale."

---

## 7. Phase 5: Monitoring with Evidently + Grafana

### 7.1 Drift Detection

**`src/fraud_detection/monitoring/drift.py`**
```python
import pandas as pd
import numpy as np
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.metrics import (
    DatasetDriftMetric, DataDriftTable,
    ClassificationQualityMetric, ClassificationClassBalance
)
import json
import logging
from datetime import datetime, timedelta
import asyncpg

logger = logging.getLogger(__name__)


async def run_drift_check(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    db_pool,
    drift_threshold: float = 0.15
) -> dict:
    """
    Compare current window of predictions/features against reference (training) distribution.

    Two types of drift to detect:
    1. Data drift: input feature distributions have shifted
       (e.g., new transaction patterns, merchant category changes)
    2. Concept drift: relationship between features and outcome has changed
       (e.g., fraudsters adapting to detection patterns)

    Evidently detects #1 directly. #2 requires labeled outcomes,
    which arrive with delay in fraud (chargebacks come days/weeks later).
    """
    # Data drift report
    data_drift_report = Report(metrics=[
        DatasetDriftMetric(drift_share_threshold=drift_threshold),
        DataDriftTable(),
    ])
    data_drift_report.run(
        reference_data=reference_data,
        current_data=current_data
    )

    drift_results = data_drift_report.as_dict()
    drift_detected = drift_results["metrics"][0]["result"]["dataset_drift"]
    drift_score = drift_results["metrics"][0]["result"]["share_of_drifted_columns"]

    # Classification performance (requires ground truth labels — use when available)
    # For real-time monitoring without labels, use proxy metrics:
    # - Prediction score distribution shift
    # - Fraud flag rate shift
    fraud_rate_current = current_data["fraud_probability"].mean()
    fraud_rate_reference = reference_data.get("fraud_probability", pd.Series([0])).mean()
    prediction_shift = abs(fraud_rate_current - fraud_rate_reference)

    result = {
        "timestamp": datetime.utcnow().isoformat(),
        "drift_detected": drift_detected,
        "drift_score": round(drift_score, 4),
        "drifted_features": [
            m["result"]["column_name"]
            for m in drift_results["metrics"][1]["result"]["drift_by_columns"].values()
            if m["result"].get("drift_detected", False)
        ],
        "fraud_rate_current": round(fraud_rate_current, 4),
        "fraud_rate_reference": round(fraud_rate_reference, 4),
        "prediction_distribution_shift": round(prediction_shift, 4),
        "trigger_retraining": drift_detected or prediction_shift > 0.05
    }

    # Persist to PostgreSQL for Grafana
    await _store_drift_metrics(result, db_pool)

    return result


async def _store_drift_metrics(metrics: dict, db_pool):
    async with db_pool.acquire() as conn:
        await conn.execute("""
            INSERT INTO drift_metrics
                (timestamp, drift_detected, drift_score, fraud_rate_current,
                 fraud_rate_reference, prediction_shift, trigger_retraining)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
        """,
            metrics["timestamp"], metrics["drift_detected"],
            metrics["drift_score"], metrics["fraud_rate_current"],
            metrics["fraud_rate_reference"], metrics["prediction_distribution_shift"],
            metrics["trigger_retraining"]
        )
```

**Design Decision: Monitoring without ground truth labels**
This is a real production challenge. In fraud detection, you don't know the true label (fraud/not fraud) at prediction time — chargebacks arrive days or weeks later. So you can't directly measure precision/recall in real-time. Instead, you monitor *proxy signals*: prediction score distribution, fraud flag rate, and feature distributions. If the score distribution shifts significantly, it's a signal the model may be degrading even before you have labels. When labels do arrive (via chargeback data), you run a delayed performance evaluation. Flag this tradeoff explicitly in your README.

---

### 7.2 PostgreSQL Schema for Monitoring

**`scripts/bootstrap_db.py`**
```sql
-- Prediction log (populated by FastAPI async logger)
CREATE TABLE predictions (
    id              BIGSERIAL PRIMARY KEY,
    transaction_id  TEXT NOT NULL,
    transaction_amt FLOAT,
    card1           INTEGER,
    fraud_probability FLOAT,
    is_fraud        BOOLEAN,
    model_version   TEXT,
    latency_ms      FLOAT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX idx_predictions_created_at ON predictions(created_at);
CREATE INDEX idx_predictions_model_version ON predictions(model_version);

-- Drift monitoring results
CREATE TABLE drift_metrics (
    id                      BIGSERIAL PRIMARY KEY,
    timestamp               TIMESTAMPTZ,
    drift_detected          BOOLEAN,
    drift_score             FLOAT,
    fraud_rate_current      FLOAT,
    fraud_rate_reference    FLOAT,
    prediction_shift        FLOAT,
    trigger_retraining      BOOLEAN
);

-- Model registry metadata (mirrors MLflow, for Grafana access)
CREATE TABLE model_versions (
    id              BIGSERIAL PRIMARY KEY,
    model_name      TEXT,
    version         TEXT,
    stage           TEXT,
    auprc           FLOAT,
    auroc           FLOAT,
    optimal_threshold FLOAT,
    registered_at   TIMESTAMPTZ,
    promoted_at     TIMESTAMPTZ
);

-- Retraining event log
CREATE TABLE retraining_events (
    id              BIGSERIAL PRIMARY KEY,
    triggered_by    TEXT,  -- 'scheduled' | 'drift_alert' | 'manual'
    trigger_details JSONB,
    started_at      TIMESTAMPTZ,
    completed_at    TIMESTAMPTZ,
    success         BOOLEAN,
    new_model_version TEXT
);
```

### 7.3 Grafana Dashboard Configuration

In `configs/grafana_dashboard.json`, define panels that query PostgreSQL via the Grafana PostgreSQL datasource:

**Key panels to build:**
1. **Fraud flag rate over time** — rolling 1h/6h/24h average `is_fraud` rate from `predictions` table. Sudden spikes = either fraud wave or model misbehavior.
2. **Prediction score distribution** — histogram of `fraud_probability`. If it shifts from a bimodal shape (confident predictions near 0 and 1) to flat, the model is losing confidence.
3. **API latency p50/p95/p99** — from `latency_ms` column. SLO target: p95 < 100ms.
4. **Drift score timeline** — from `drift_metrics`. Annotation when retraining triggered.
5. **Model version timeline** — when each model version was deployed and its AUPRC score.

---

## 8. Phase 6: Automated Retraining Pipeline

### 8.1 Lambda Trigger

**`infrastructure/lambda/drift_trigger.py`**
```python
import boto3
import json
import logging
import os
import psycopg2

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def handler(event, context):
    """
    Lambda function triggered by:
    1. CloudWatch Events schedule (daily check)
    2. SNS notification from Evidently drift detection
    3. Manual invocation

    Checks drift metrics in PostgreSQL. If retraining is warranted,
    triggers the Airflow DAG via REST API or starts a SageMaker job directly.
    """
    trigger_reason = event.get("trigger_reason", "scheduled_check")
    logger.info(f"Drift check triggered by: {trigger_reason}")

    # Check latest drift metrics
    drift_result = check_drift_metrics()

    if drift_result["should_retrain"]:
        logger.info(
            f"Retraining triggered. Drift score: {drift_result['drift_score']}, "
            f"Reason: {drift_result['reason']}"
        )
        trigger_retraining_dag(drift_result)
        log_retraining_event(trigger_reason, drift_result)
        return {
            "statusCode": 200,
            "body": json.dumps({
                "action": "retraining_triggered",
                "reason": drift_result["reason"]
            })
        }
    else:
        logger.info("No retraining needed.")
        return {
            "statusCode": 200,
            "body": json.dumps({"action": "no_action"})
        }


def check_drift_metrics() -> dict:
    conn = psycopg2.connect(os.environ["POSTGRES_URL"])
    cursor = conn.cursor()

    # Get latest drift metrics (last 24 hours)
    cursor.execute("""
        SELECT drift_score, trigger_retraining, prediction_shift
        FROM drift_metrics
        WHERE timestamp > NOW() - INTERVAL '24 hours'
        ORDER BY timestamp DESC
        LIMIT 1
    """)
    row = cursor.fetchone()
    conn.close()

    if not row:
        return {"should_retrain": False, "reason": "no_recent_drift_data"}

    drift_score, trigger_flag, pred_shift = row
    return {
        "should_retrain": trigger_flag,
        "drift_score": drift_score,
        "prediction_shift": pred_shift,
        "reason": "drift_threshold_exceeded" if trigger_flag else "within_bounds"
    }


def trigger_retraining_dag(drift_result: dict):
    """Trigger Airflow DAG via its REST API."""
    import urllib3
    import base64

    airflow_url = os.environ["AIRFLOW_API_URL"]
    auth = base64.b64encode(
        f"{os.environ['AIRFLOW_USER']}:{os.environ['AIRFLOW_PASSWORD']}".encode()
    ).decode()

    http = urllib3.PoolManager()
    response = http.request(
        "POST",
        f"{airflow_url}/api/v1/dags/fraud_model_training/dagRuns",
        body=json.dumps({
            "conf": {"trigger_reason": "drift_alert", **drift_result}
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Basic {auth}"
        }
    )
    logger.info(f"Airflow trigger response: {response.status}")
```

---

## 9. Phase 7: Infrastructure as Code

### 9.1 Terraform Structure

**`infrastructure/main.tf`**
```hcl
terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  # Store state in S3 for team collaboration
  backend "s3" {
    bucket = "your-terraform-state-bucket"
    key    = "fraud-detection/terraform.tfstate"
    region = "us-west-2"
  }
}

provider "aws" {
  region = var.aws_region
}

# --- S3 Buckets ---
module "data_lake" {
  source      = "./modules/s3"
  bucket_name = "${var.project_name}-data-lake-${var.environment}"
  versioning  = true
  lifecycle_rules = {
    raw_data_retention_days       = 90
    processed_data_retention_days = 365
  }
}

module "model_artifacts" {
  source      = "./modules/s3"
  bucket_name = "${var.project_name}-model-artifacts-${var.environment}"
  versioning  = true
}

# --- ECR Repository ---
resource "aws_ecr_repository" "fraud_api" {
  name                 = "${var.project_name}-api"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true  # Security scanning on every push
  }

  lifecycle {
    prevent_destroy = true  # Don't accidentally delete production images
  }
}

# --- RDS PostgreSQL ---
module "postgres" {
  source = "./modules/rds"

  identifier     = "${var.project_name}-${var.environment}"
  engine_version = "15.3"
  instance_class = "db.t3.medium"
  db_name        = "fraud_detection"

  # Multi-AZ only in production
  multi_az = var.environment == "prod" ? true : false

  backup_retention_period = 7  # days
}

# --- Lambda for drift trigger ---
module "drift_trigger_lambda" {
  source = "./modules/lambda"

  function_name = "${var.project_name}-drift-trigger"
  runtime       = "python3.11"
  handler       = "drift_trigger.handler"
  source_path   = "../infrastructure/lambda"

  environment_variables = {
    POSTGRES_URL    = module.postgres.connection_string
    AIRFLOW_API_URL = var.airflow_api_url
  }
}

# CloudWatch scheduled trigger (daily at 3am)
resource "aws_cloudwatch_event_rule" "daily_drift_check" {
  name                = "daily-drift-check"
  schedule_expression = "cron(0 3 * * ? *)"
}

resource "aws_cloudwatch_event_target" "trigger_lambda" {
  rule      = aws_cloudwatch_event_rule.daily_drift_check.name
  target_id = "DriftTriggerLambda"
  arn       = module.drift_trigger_lambda.function_arn
}
```

**Design Decision: Why Terraform over CloudFormation?**
Terraform is cloud-agnostic (you can use the same mental model for GCP/Azure), has a more readable HCL syntax, and has a larger community ecosystem. CloudFormation is tightly AWS-integrated, which is an advantage if you're committed to AWS, but Terraform's portability is worth the tradeoff. Either is a valid answer — the important thing is to have *some* IaC, not to hand-click resources in the console.

---

## 10. Phase 8: CI/CD Basics

### 10.1 GitHub Actions CI

**`.github/workflows/ci.yml`**
```yaml
name: CI

on:
  pull_request:
    branches: [main, develop]
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:15
        env:
          POSTGRES_PASSWORD: testpassword
          POSTGRES_DB: fraud_detection_test
        options: >-
          --health-cmd pg_isready
          --health-interval 10s
          --health-timeout 5s
          --health-retries 5
      redis:
        image: redis:7
        options: >-
          --health-cmd "redis-cli ping"
          --health-interval 10s

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: |
          pip install -e ".[dev]"

      - name: Lint with ruff
        run: ruff check src/ tests/

      - name: Type check with mypy
        run: mypy src/fraud_detection --ignore-missing-imports

      - name: Run unit tests
        run: pytest tests/unit/ -v --cov=fraud_detection --cov-report=xml

      - name: Run integration tests
        run: pytest tests/integration/ -v
        env:
          POSTGRES_URL: postgresql://postgres:testpassword@localhost/fraud_detection_test
          REDIS_HOST: localhost

      - name: Upload coverage
        uses: codecov/codecov-action@v3

  build-docker:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v4

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: us-west-2

      - name: Login to ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v2

      - name: Build and push Docker image
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          IMAGE_TAG: ${{ github.sha }}
        run: |
          docker build -t $ECR_REGISTRY/fraud-detection-api:$IMAGE_TAG .
          docker build -t $ECR_REGISTRY/fraud-detection-api:latest .
          docker push $ECR_REGISTRY/fraud-detection-api:$IMAGE_TAG
          docker push $ECR_REGISTRY/fraud-detection-api:latest
```

---

## 11. Docker Compose for Local Development

**`docker-compose.yml`**
```yaml
version: "3.9"

services:
  # Main API service
  api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - POSTGRES_URL=postgresql://fraud_user:password@postgres:5432/fraud_detection
      - REDIS_HOST=redis
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - MODEL_STAGE=Production
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    volumes:
      - ./configs:/app/configs
    command: uvicorn fraud_detection.serving.app:app --host 0.0.0.0 --port 8000 --reload

  # MLflow tracking server
  mlflow:
    image: python:3.11-slim
    ports:
      - "5000:5000"
    environment:
      - MLFLOW_BACKEND_STORE_URI=postgresql://fraud_user:password@postgres:5432/mlflow
      - MLFLOW_ARTIFACT_ROOT=s3://your-bucket/mlflow-artifacts
    depends_on:
      - postgres
    command: >
      bash -c "pip install mlflow psycopg2-binary boto3 &&
               mlflow server --host 0.0.0.0 --port 5000
               --backend-store-uri postgresql://fraud_user:password@postgres:5432/mlflow
               --default-artifact-root s3://your-bucket/mlflow-artifacts"

  # PostgreSQL
  postgres:
    image: postgres:15
    environment:
      POSTGRES_USER: fraud_user
      POSTGRES_PASSWORD: password
      POSTGRES_DB: fraud_detection
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./scripts/bootstrap_db.sql:/docker-entrypoint-initdb.d/bootstrap.sql
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U fraud_user"]
      interval: 10s
      timeout: 5s
      retries: 5

  # Redis for online feature store
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s

  # Grafana for monitoring dashboard
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana
      - ./configs/grafana_dashboard.json:/etc/grafana/provisioning/dashboards/fraud_dashboard.json
    depends_on:
      - postgres

  # Airflow (simplified single-container for local dev)
  airflow:
    image: apache/airflow:2.8.0
    ports:
      - "8080:8080"
    environment:
      - AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://fraud_user:password@postgres:5432/airflow
      - AIRFLOW__CORE__EXECUTOR=LocalExecutor
      - AIRFLOW__CORE__FERNET_KEY=your-fernet-key-here
    volumes:
      - ./airflow/dags:/opt/airflow/dags
    depends_on:
      - postgres
    command: >
      bash -c "airflow db init && airflow users create
               --username admin --password admin
               --firstname Admin --lastname User
               --role Admin --email admin@example.com &&
               airflow webserver"

volumes:
  postgres_data:
  grafana_data:
```

**`Dockerfile`** (for the API service)
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first (Docker layer caching)
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .

# Copy application code
COPY src/ ./src/
COPY configs/ ./configs/

# Create non-root user (security best practice)
RUN adduser --disabled-password --gecos "" appuser
USER appuser

EXPOSE 8000

# Use gunicorn with uvicorn workers in production
CMD ["gunicorn", "fraud_detection.serving.app:app",
     "-w", "4", "-k", "uvicorn.workers.UvicornWorker",
     "--bind", "0.0.0.0:8000",
     "--timeout", "60",
     "--access-logfile", "-"]
```

**Design Decision: Multi-worker production serving**
The Dockerfile uses `gunicorn` with `uvicorn` workers, not just `uvicorn` alone. Single `uvicorn` is fine for development but doesn't utilize multiple CPU cores. Gunicorn as the process manager handles worker spawning, restarts on crash, and graceful reloads. The `CMD` in the Dockerfile overrides the `command` in docker-compose for production — you can still run `uvicorn --reload` locally via docker-compose override.

---

## 12. Interview Talking Points by Component

### On class imbalance
> "I used a layered approach: scale_pos_weight adjusts the loss function, SMOTE creates synthetic minority samples — applied inside CV folds to prevent leakage — and threshold tuning decouples the decision boundary from the model's probability outputs. In production, the threshold is a config parameter, not hardcoded, so business teams can adjust the FP/FN tradeoff without a retrain."

### On evaluation metrics
> "I deliberately avoided accuracy — it's meaningless with 96.5% class imbalance. I used AUC-PR as the primary offline metric because it focuses on the positive class. For online monitoring, I track the fraud flag rate and prediction score distribution since I don't have ground truth labels at prediction time. When chargeback data arrives, I run a delayed performance evaluation."

### On train/serve skew
> "This was the main reason I used Feast. Without a feature store, you end up writing feature transformation logic twice — once for training in a notebook and once in the API. Any divergence is silent and causes the model to see different distributions in production than it trained on. Feast gives you a single source of truth for feature definitions."

### On temporal splitting
> "I split training data by time, not randomly. A random split would allow 'future' transactions into the training set, making the model look better in validation than it performs in production. In fraud detection specifically, patterns evolve — fraudsters adapt — so your validation set needs to represent the model's actual future."

### On monitoring without labels
> "In fraud detection, you don't observe ground truth immediately. A fraudulent transaction might not generate a chargeback for weeks. So real-time monitoring relies on proxy signals: has the model's score distribution shifted? Has the fraud flag rate changed dramatically? These don't tell you about true precision/recall but they're early warning indicators. Labeled performance comes later via a delayed evaluation pipeline."

### On the overall architecture
> "The goal was to build something that fails safely and recovers automatically. Data validation prevents bad inputs from reaching the model. The model only gets promoted if it clears a performance gate. Monitoring detects drift and triggers retraining. At every stage, there's either a hard check or an automated recovery path."

---

## 13. What I Would Do Differently / Next Steps

### If I were building this for a real production system:

**1. Online learning / incremental updates**
LightGBM doesn't support true online learning, but you can implement a sliding-window retraining strategy with more frequent updates — daily rather than weekly. For very high-volume fraud systems, consider a two-layer architecture: a fast, simple model (logistic regression) that updates in near-real-time, with the LightGBM model as a slower but more accurate second layer.

**2. A/B testing framework for model rollout**
Instead of hard-switching model versions, a shadow deployment pattern would let you run the new model in parallel (logging predictions but not acting on them) and compare distributions before promoting. Or a canary rollout: 5% of traffic to the new model, gradually increasing if metrics hold.

**3. Graph-based features**
The current feature set is card-centric. Real fraud detection benefits enormously from graph features: connections between cards, devices, IP addresses, and merchants. A transaction that touches a card, device, and email address all previously seen in fraud is far more suspicious than any single-entity feature captures. This would require a graph database (Neo4j or Neptune) and GNN-based features.

**4. Chargeback feedback loop**
The most impactful production improvement: pipe chargeback data back as labeled training examples. This closes the ground truth loop and allows continuous evaluation of true precision/recall, not just proxy metrics.

**5. Model interpretability for regulators**
Financial services face regulatory scrutiny on model decisions. SHAP gives local explanations, but regulators want global model explainability, documentation of feature importance, and evidence of fairness testing (the model shouldn't disproportionately flag transactions from certain demographic groups). I'd add Fairlearn to test for demographic parity across geographic/demographic features.

**6. Feature store migration to Tecton or Databricks Feature Store**
Feast is excellent for demonstrating the concept, but in a high-throughput production environment, a managed feature store (Tecton, Databricks) handles operational concerns like feature freshness SLAs, backfill, and monitoring that Feast requires you to manage yourself.

**7. Proper secrets management**
The current setup uses `.env` files and environment variables. In production, all secrets would go through AWS Secrets Manager or HashiCorp Vault, with IAM roles rather than static credentials.

**8. Load testing**
Before real production deployment, I'd run k6 or Locust load tests to establish p95/p99 latency under realistic transaction volumes and identify the concurrency limit of the current serving setup. This would also validate whether Redis is the bottleneck or the model itself.

---

*This guide covers the architecture and design decisions. Each phase builds on the previous — start with the data layer and training pipeline before touching serving or monitoring. The most interview-valuable components, in order: (1) temporal splitting + leakage discussion, (2) evaluation metric choices, (3) train/serve skew via Feast, (4) async serving design, (5) monitoring without ground truth labels.*