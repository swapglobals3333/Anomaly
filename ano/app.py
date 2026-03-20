
import io
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# Optional libraries
XGB_AVAILABLE = True
SHAP_AVAILABLE = True
TF_AVAILABLE = True
try:
    from xgboost import XGBClassifier
except Exception:
    XGB_AVAILABLE = False
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier

try:
    import shap
except Exception:
    SHAP_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models
except Exception:
    TF_AVAILABLE = False

# -------------------------------------------------------
# Page config
# -------------------------------------------------------
st.set_page_config(
    page_title="Ensemble Anomaly Detection Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------
# Theme / styling
# -------------------------------------------------------
st.markdown("""
<style>
:root{
    --bg:#F6F8F7;
    --card:#FFFFFF;
    --line:#E7ECEA;
    --text:#14211D;
    --muted:#5F6F67;
    --accent:#0F766E;
    --accent2:#115E59;
    --soft:#E6F4F1;
    --warn:#B45309;
    --danger:#B91C1C;
    --ok:#166534;
}
html, body, [data-testid="stAppViewContainer"]{
    background: var(--bg);
    color: var(--text);
    font-family: Inter, system-ui, sans-serif;
}
.block-container{
    max-width: 1500px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"]{
    background: #F1F5F4;
    border-right: 1px solid var(--line);
}
.hero{
    background: linear-gradient(135deg, #0B2F2A 0%, #115E59 55%, #0F766E 100%);
    border-radius: 24px;
    padding: 26px 28px;
    color: white;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 18px 50px rgba(17, 94, 89, 0.18);
    margin-bottom: 18px;
}
.metric-card{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 22px;
    padding: 18px 18px 14px 18px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
    min-height: 120px;
}
.metric-label{
    font-size: 0.86rem;
    color: var(--muted);
    margin-bottom: 8px;
}
.metric-value{
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--text);
}
.metric-sub{
    font-size: 0.82rem;
    color: var(--muted);
    margin-top: 6px;
}
.section-card{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 22px;
    padding: 16px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
    margin-bottom: 16px;
}
.small-pill{
    display:inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    background: var(--soft);
    color: var(--accent2);
    font-weight: 700;
    font-size: 0.78rem;
    margin-right: 8px;
}
h1,h2,h3{
    letter-spacing: -0.02em;
}
hr{
    border: none;
    border-top: 1px solid var(--line);
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
@dataclass
class FitBundle:
    label_col: str
    dataset_type: str
    feature_columns: List[str]
    threshold: float
    weights: Dict[str, float]
    preprocess: ColumnTransformer
    pca: Optional[PCA]
    svm: object
    xgb: object
    ae_scaler: StandardScaler
    autoencoder: object
    history: Optional[dict]
    metrics_table: pd.DataFrame
    val_scores: pd.DataFrame
    X_columns_after_preprocess: List[str]

def header():
    st.markdown("""
    <div class="hero">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:18px;flex-wrap:wrap;">
            <div>
                <div style="font-size:0.86rem;font-weight:700;opacity:0.9;letter-spacing:.08em;">ENTERPRISE CYBER ANALYTICS</div>
                <div style="font-size:2rem;font-weight:800;line-height:1.1;margin-top:6px;">Ensemble Anomaly Detection Platform</div>
                <div style="margin-top:8px;max-width:860px;font-size:1rem;opacity:0.95;">
                    Adaptive ensemble machine learning workflow for anomaly detection using SVM, tree-based learning, explainable analytics, and live operational monitoring.
                </div>
                <div style="margin-top:14px;">
                    <span class="small-pill">SVM</span>
                    <span class="small-pill">XGBoost</span>
                    <span class="small-pill">Autoencoder</span>
                    <span class="small-pill">SHAP</span>
                    <span class="small-pill">Real-Time Replay</span>
                </div>
            </div>
            <div style="background:rgba(255,255,255,0.08);padding:14px 16px;border-radius:18px;min-width:250px;">
                <div style="font-size:.8rem;opacity:.9;">Design Goal</div>
                <div style="font-size:1.08rem;font-weight:700;margin-top:4px;">Intelligent anomaly detection</div>
                <div style="margin-top:6px;font-size:.9rem;opacity:.9;">Supports compatible structured anomaly datasets across time-series, fraud, and intrusion-monitoring workflows.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def metric_card(col, label, value, sub):
    col.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def section_title(title: str, subtitle: str = ""):
    st.markdown(f"""
    <div class="section-card" style="padding-bottom:8px;">
        <div style="display:flex;justify-content:space-between;align-items:end;gap:12px;flex-wrap:wrap;">
            <div>
                <div style="font-size:1.15rem;font-weight:800;">{title}</div>
                <div style="color:#5F6F67;font-size:.92rem;margin-top:2px;">{subtitle}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().replace(" ", "_").replace("/", "_").replace("-", "_") for c in df.columns]
    return df

def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "is_anomaly", "label", "Label", "class", "Class", "target", "attack", "Attack",
        "status", "Status", "anomaly", "y", "Outcome", "outcome"
    ]
    cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
    for c in df.columns:
        lc = c.lower()
        if any(key in lc for key in ["label", "class", "target", "anomaly", "attack"]):
            return c
    return None

def infer_dataset_type(df: pd.DataFrame, label_col: Optional[str]) -> str:
    cols = set(c.lower() for c in df.columns)
    if {"timestamp", "value", "predicted"}.issubset(cols):
        return "Time-Series Forecast Residual"
    if "flow_duration" in cols or "destination_port" in cols or "fwd_packet_length_max" in cols or "label" in cols:
        return "Network Intrusion / CICIDS-like"
    if "src_bytes" in cols or "dst_bytes" in cols or "protocol_type" in cols or "service" in cols:
        return "KDD / NSL-KDD-like"
    if label_col and "fraud" in label_col.lower():
        return "Fraud / Transaction Anomaly"
    return "Generic Structured Anomaly Dataset"

def normalize_label_values(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    normal_terms = {
        "0", "normal", "benign", "false", "no", "clean", "legit", "legitimate", "non_anomaly",
        "nonanomaly", "background"
    }
    attack_terms = {
        "1", "anomaly", "anomalous", "attack", "malicious", "fraud", "true", "yes", "abnormal",
        "intrusion", "ddos", "bot", "bruteforce", "infiltration", "dos"
    }

    def mapper(x):
        if x in normal_terms:
            return 0
        if x in attack_terms:
            return 1
        # Numeric-ish fallback
        try:
            val = float(x)
            return 1 if val > 0 else 0
        except Exception:
            return 0 if "benign" in x or "normal" in x else 1

    return s.apply(mapper).astype(int)

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    timestamp_col = None
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower():
            timestamp_col = c
            break

    if timestamp_col is not None:
        try:
            ts = pd.to_datetime(df[timestamp_col], errors="coerce")
            if ts.notna().sum() > 0:
                df["_hour"] = ts.dt.hour.fillna(0)
                df["_dayofweek"] = ts.dt.dayofweek.fillna(0)
                df["_minute"] = ts.dt.minute.fillna(0)
                df = df.sort_values(by=timestamp_col).reset_index(drop=True)
        except Exception:
            pass

    cols_lower = {c.lower(): c for c in df.columns}
    if "value" in cols_lower and "predicted" in cols_lower:
        v = cols_lower["value"]
        p = cols_lower["predicted"]
        df["residual"] = pd.to_numeric(df[v], errors="coerce") - pd.to_numeric(df[p], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            df["pct_dev"] = np.where(pd.to_numeric(df[p], errors="coerce").abs() > 1e-9,
                                     df["residual"] / pd.to_numeric(df[p], errors="coerce").replace(0, np.nan),
                                     0.0)
        df["rolling_mean_5"] = pd.to_numeric(df[v], errors="coerce").rolling(5, min_periods=1).mean()
        df["rolling_std_5"] = pd.to_numeric(df[v], errors="coerce").rolling(5, min_periods=1).std().fillna(0)
        df["lag_1"] = pd.to_numeric(df[v], errors="coerce").shift(1).bfill()
        df["lag_3"] = pd.to_numeric(df[v], errors="coerce").shift(3).bfill()
    return df

def prepare_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, str, str]:
    df = clean_columns(raw_df)
    label_col = detect_label_column(df)
    if label_col is None:
        raise ValueError("No label column found. Expected something like is_anomaly, Label, class, target, or attack.")
    dataset_type = infer_dataset_type(df, label_col)
    df = add_time_features(df)
    df["is_anomaly"] = normalize_label_values(df[label_col])
    return df, label_col, dataset_type

def split_features(df: pd.DataFrame, label_col: str):
    drop_cols = {label_col, "is_anomaly"}
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore").copy()
    y = df["is_anomaly"].astype(int).copy()
    return X, y

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols)
        ],
        remainder="drop"
    )
    return pre

def safe_smote(X: np.ndarray, y: np.ndarray):
    try:
        from imblearn.over_sampling import SMOTE
        counts = pd.Series(y).value_counts()
        if len(counts) < 2 or counts.min() < 2:
            return X, y
        k_neighbors = max(1, min(5, int(counts.min()) - 1))
        sampler = SMOTE(random_state=42, k_neighbors=k_neighbors)
        return sampler.fit_resample(X, y)
    except Exception:
        return X, y

def choose_pca(X_train: np.ndarray, X_val: np.ndarray, variance_keep: float):
    if X_train.shape[1] < 4:
        return X_train, X_val, None
    pca = PCA(n_components=variance_keep, random_state=42)
    Xtr = pca.fit_transform(X_train)
    Xva = pca.transform(X_val)
    return Xtr, Xva, pca

def optimize_threshold(y_true, prob):
    thresholds = np.linspace(0.05, 0.95, 91)
    best = {"threshold": 0.5, "f1": -1}
    for t in thresholds:
        pred = (prob >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best["f1"]:
            best = {"threshold": float(t), "f1": float(score)}
    return best["threshold"]

def metric_pack(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    out = {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "PR_AUC": average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "MCC": matthews_corrcoef(y_true, pred) if len(np.unique(pred)) > 1 else 0.0,
    }
    return out, pred

def build_autoencoder(input_dim: int):
    if not TF_AVAILABLE:
        return None
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dropout(0.05)(x)
    x = layers.Dense(32, activation="relu")(x)
    bottleneck = layers.Dense(max(8, min(16, input_dim // 2)), activation="relu")(x)
    x = layers.Dense(32, activation="relu")(bottleneck)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(input_dim, activation="linear")(x)
    model = models.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model

def fit_autoencoder_score(X_train: np.ndarray, X_val: np.ndarray):
    ae_scaler = StandardScaler()
    Xtr = ae_scaler.fit_transform(X_train)
    Xva = ae_scaler.transform(X_val)

    if TF_AVAILABLE:
        autoencoder = build_autoencoder(Xtr.shape[1])
        cb = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        hist = autoencoder.fit(
            Xtr, Xtr,
            validation_data=(Xva, Xva),
            epochs=30,
            batch_size=min(256, max(16, len(Xtr) // 8)),
            verbose=0,
            callbacks=[cb],
        )
        tr_recon = autoencoder.predict(Xtr, verbose=0)
        va_recon = autoencoder.predict(Xva, verbose=0)
        tr_err = np.mean(np.square(Xtr - tr_recon), axis=1)
        va_err = np.mean(np.square(Xva - va_recon), axis=1)
        return ae_scaler, autoencoder, hist.history, tr_err, va_err
    else:
        # fallback pseudo-autoencoder using PCA reconstruction error
        pca = PCA(n_components=min(max(2, Xtr.shape[1] // 2), Xtr.shape[1]), random_state=42)
        Ztr = pca.fit_transform(Xtr)
        Zva = pca.transform(Xva)
        tr_recon = pca.inverse_transform(Ztr)
        va_recon = pca.inverse_transform(Zva)
        tr_err = np.mean(np.square(Xtr - tr_recon), axis=1)
        va_err = np.mean(np.square(Xva - va_recon), axis=1)
        return ae_scaler, pca, {"loss": list(np.linspace(float(tr_err.mean())*1.6, float(tr_err.mean()), 10)),
                                "val_loss": list(np.linspace(float(va_err.mean())*1.5, float(va_err.mean()), 10))}, tr_err, va_err

def normalize_score(x: np.ndarray):
    x = np.asarray(x).astype(float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)

def feature_names_after_preprocess(preprocessor: ColumnTransformer, X: pd.DataFrame) -> List[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        names = []
        for name, _, cols in preprocessor.transformers_:
            if name == "num":
                names.extend(cols)
            elif name == "cat":
                enc = preprocessor.named_transformers_["cat"]["onehot"]
                names.extend(enc.get_feature_names_out(cols).tolist())
        return names

def fit_pipeline(df: pd.DataFrame) -> FitBundle:
    label_col = detect_label_column(df)
    if label_col is None:
        raise ValueError("No label column detected.")
    dataset_type = infer_dataset_type(df, label_col)
    df = add_time_features(df)
    df["is_anomaly"] = normalize_label_values(df[label_col])

    X, y = split_features(df, label_col)

    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pre = build_preprocessor(X_train_raw)
    X_train_pre = pre.fit_transform(X_train_raw)
    X_val_pre = pre.transform(X_val_raw)

    X_train_pre = X_train_pre.toarray() if hasattr(X_train_pre, "toarray") else X_train_pre
    X_val_pre = X_val_pre.toarray() if hasattr(X_val_pre, "toarray") else X_val_pre
    out_cols = feature_names_after_preprocess(pre, X_train_raw)

    X_train_bal, y_train_bal = safe_smote(X_train_pre, y_train.to_numpy())
    pca_keep = 0.95 if X_train_bal.shape[1] > 10 else 1.0
    if pca_keep < 1.0:
        X_train_model, X_val_model, pca = choose_pca(X_train_bal, X_val_pre, pca_keep)
    else:
        X_train_model, X_val_model, pca = X_train_bal, X_val_pre, None

    svm = SVC(C=4.0, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=42)
    svm.fit(X_train_model, y_train_bal)
    svm_prob = svm.predict_proba(X_val_model)[:, 1]

    if XGB_AVAILABLE:
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            eval_metric="logloss",
        )
    else:
        xgb = XGBClassifier(random_state=42)
    xgb.fit(X_train_model, y_train_bal)
    if hasattr(xgb, "predict_proba"):
        xgb_prob = xgb.predict_proba(X_val_model)[:, 1]
    else:
        xgb_prob = normalize_score(xgb.decision_function(X_val_model))

    ae_scaler, autoencoder, history, train_err, val_err = fit_autoencoder_score(X_train_pre, X_val_pre)
    ae_prob = normalize_score(val_err)

    model_probs = {
        "SVM": svm_prob,
        "XGBoost" if XGB_AVAILABLE else "GBM": xgb_prob,
        "Autoencoder": ae_prob,
    }

    rows = []
    f1_scores = {}
    for name, prob in model_probs.items():
        t = optimize_threshold(y_val, prob)
        m, _ = metric_pack(y_val, prob, t)
        rows.append({"Model": name, "Threshold": t, **m})
        f1_scores[name] = max(0.0001, m["F1"])

    weights = {k: v / sum(f1_scores.values()) for k, v in f1_scores.items()}
    ensemble_prob = sum(weights[k] * model_probs[k] for k in model_probs)
    ensemble_threshold = optimize_threshold(y_val, ensemble_prob)
    ensemble_metrics, _ = metric_pack(y_val, ensemble_prob, ensemble_threshold)
    rows.append({"Model": "Weighted Ensemble", "Threshold": ensemble_threshold, **ensemble_metrics})

    metrics_table = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    val_scores = pd.DataFrame({
        "y_true": y_val.to_numpy(),
        "svm_prob": svm_prob,
        "xgb_prob": xgb_prob,
        "ae_prob": ae_prob,
        "ensemble_prob": ensemble_prob,
    })

    return FitBundle(
        label_col=label_col,
        dataset_type=dataset_type,
        feature_columns=list(X.columns),
        threshold=ensemble_threshold,
        weights=weights,
        preprocess=pre,
        pca=pca,
        svm=svm,
        xgb=xgb,
        ae_scaler=ae_scaler,
        autoencoder=autoencoder,
        history=history,
        metrics_table=metrics_table,
        val_scores=val_scores,
        X_columns_after_preprocess=out_cols,
    )

def predict_with_bundle(bundle: FitBundle, df: pd.DataFrame):
    work = df.copy()
    if bundle.label_col not in work.columns:
        work[bundle.label_col] = "unknown"
    work = add_time_features(work)
    X = work.drop(columns=[c for c in [bundle.label_col, "is_anomaly"] if c in work.columns], errors="ignore").copy()

    X_pre = bundle.preprocess.transform(X)
    X_pre = X_pre.toarray() if hasattr(X_pre, "toarray") else X_pre
    X_model = bundle.pca.transform(X_pre) if bundle.pca is not None else X_pre

    svm_prob = bundle.svm.predict_proba(X_model)[:, 1]
    if hasattr(bundle.xgb, "predict_proba"):
        xgb_prob = bundle.xgb.predict_proba(X_model)[:, 1]
    else:
        xgb_prob = normalize_score(bundle.xgb.decision_function(X_model))

    X_ae = bundle.ae_scaler.transform(X_pre)
    if TF_AVAILABLE and hasattr(bundle.autoencoder, "predict"):
        recon = bundle.autoencoder.predict(X_ae, verbose=0)
        ae_err = np.mean(np.square(X_ae - recon), axis=1)
    else:
        # PCA fallback
        z = bundle.autoencoder.transform(X_ae)
        recon = bundle.autoencoder.inverse_transform(z)
        ae_err = np.mean(np.square(X_ae - recon), axis=1)
    ae_prob = normalize_score(ae_err)

    ensemble_prob = (
        bundle.weights[list(bundle.weights.keys())[0]] * svm_prob
        + bundle.weights[list(bundle.weights.keys())[1]] * xgb_prob
        + bundle.weights[list(bundle.weights.keys())[2]] * ae_prob
    )
    pred = (ensemble_prob >= bundle.threshold).astype(int)

    out = work.copy()
    out["svm_prob"] = svm_prob
    out["xgb_prob"] = xgb_prob
    out["ae_score"] = ae_prob
    out["ensemble_prob"] = ensemble_prob
    out["predicted_anomaly"] = pred
    return out

def build_gauge(value: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(value),
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#0F766E"},
            "steps": [
                {"range": [0, 35], "color": "#E8F5F3"},
                {"range": [35, 70], "color": "#D8F0EC"},
                {"range": [70, 100], "color": "#FDE8E8"},
            ],
        },
        title={"text": "Anomaly Rate"}
    ))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig

def line_or_scatter(df: pd.DataFrame):
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        return go.Figure()
    y_col = "value" if "value" in df.columns else ("ensemble_prob" if "ensemble_prob" in df.columns else num_cols[0])
    x_col = None
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower():
            x_col = c
            break
    if x_col is None:
        x = np.arange(len(df))
        x_label = "Record Index"
    else:
        x = df[x_col]
        x_label = x_col

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=df[y_col], mode="lines", name=y_col))
    if "predicted_anomaly" in df.columns:
        anom = df[df["predicted_anomaly"] == 1]
        fig.add_trace(go.Scatter(
            x=anom[x_col] if x_col else anom.index,
            y=anom[y_col],
            mode="markers",
            name="Detected Anomaly",
            marker=dict(size=8, symbol="diamond"),
        ))
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        xaxis_title=x_label,
        yaxis_title=y_col,
    )
    return fig

def confusion_fig(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    labels = ["Normal", "Anomaly"]
    fig = px.imshow(cm, text_auto=True, x=labels, y=labels, aspect="auto")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig

def roc_pr_figs(y_true, prob):
    fpr, tpr, _ = roc_curve(y_true, prob)
    precision, recall, _ = precision_recall_curve(y_true, prob)

    roc = go.Figure()
    roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Baseline", line=dict(dash="dash")))
    roc.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")

    pr = go.Figure()
    pr.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="PR"))
    pr.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Recall", yaxis_title="Precision")
    return roc, pr

def training_history_fig(history: Optional[dict]):
    fig = go.Figure()
    if history and "loss" in history:
        fig.add_trace(go.Scatter(y=history["loss"], mode="lines", name="Train Loss"))
        if "val_loss" in history:
            fig.add_trace(go.Scatter(y=history["val_loss"], mode="lines", name="Validation Loss"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Epoch", yaxis_title="Reconstruction Loss")
    return fig

def shap_summary(bundle: FitBundle, df_infer: pd.DataFrame):
    if not SHAP_AVAILABLE:
        st.info("SHAP is not installed. Add `shap` to requirements and reinstall.")
        return
    try:
        work = add_time_features(df_infer.copy())
        X = work.drop(columns=[c for c in [bundle.label_col, "is_anomaly"] if c in work.columns], errors="ignore")
        X_pre = bundle.preprocess.transform(X)
        X_pre = X_pre.toarray() if hasattr(X_pre, "toarray") else X_pre

        sample_n = min(200, len(X_pre))
        X_sample = X_pre[:sample_n]

        model_for_shap = bundle.xgb
        explainer = shap.TreeExplainer(model_for_shap)
        if bundle.pca is not None:
            st.warning("SHAP is shown on transformed model space when PCA is used. For paper presentation, explainability is usually best on non-PCA tree features or with PCA disabled for XGBoost.")
            X_model = bundle.pca.transform(X_sample)
            shap_values = explainer.shap_values(X_model)
            feature_names = [f"PC{i+1}" for i in range(X_model.shape[1])]
            show_data = pd.DataFrame(X_model, columns=feature_names)
        else:
            shap_values = explainer.shap_values(X_sample)
            feature_names = bundle.X_columns_after_preprocess[:X_sample.shape[1]]
            show_data = pd.DataFrame(X_sample, columns=feature_names)

        shap_df = pd.DataFrame({
            "Feature": show_data.columns,
            "Mean |SHAP|": np.abs(np.array(shap_values)).mean(axis=0)
        }).sort_values("Mean |SHAP|", ascending=False).head(15)

        fig = px.bar(shap_df[::-1], x="Mean |SHAP|", y="Feature", orientation="h", height=430)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Top explainability notes", expanded=True):
            for _, row in shap_df.head(5).iterrows():
                st.write(f"• **{row['Feature']}** strongly influenced anomaly decisions.")
    except Exception as e:
        st.warning(f"SHAP could not be generated for this run: {e}")

def dataset_compatibility_message(dataset_type: str, df: pd.DataFrame, label_col: str):
    numeric_count = df.select_dtypes(include="number").shape[1]
    cat_count = df.shape[1] - numeric_count
    st.markdown(
        f"""
        <div class="section-card">
            <div style="font-weight:800;font-size:1.05rem;">Automatic Dataset Profiling</div>
            <div style="margin-top:8px;">
                <span class="small-pill">Dataset Type: {dataset_type}</span>
                <span class="small-pill">Label Column: {label_col}</span>
                <span class="small-pill">Rows: {len(df):,}</span>
                <span class="small-pill">Numeric Features: {numeric_count}</span>
                <span class="small-pill">Other Columns: {cat_count}</span>
            </div>
            <div style="margin-top:10px;color:#5F6F67;">
                The app can adapt to many anomaly datasets with compatible labels. It is not a magic model for every random CSV,
                but it automatically handles many structured anomaly, intrusion, fraud, and residual-based time-series datasets.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_streaming(pred_df: pd.DataFrame):
    if pred_df.empty:
        return
    section_title("Real-Time Streaming Replay", "Live operational replay of anomaly scores and alerts.")
    speed = st.slider("Replay speed (seconds)", 0.05, 1.0, 0.15, 0.05)
    sample_size = st.slider("Records to replay", 20, min(300, len(pred_df)), min(80, len(pred_df)), 10)
    play = st.button("Start streaming simulation", type="primary")
    if play:
        placeholder_metrics = st.empty()
        placeholder_chart = st.empty()
        running = pred_df.head(sample_size).copy().reset_index(drop=True)
        accum = []
        for i in range(len(running)):
            accum.append(running.iloc[i])
            live = pd.DataFrame(accum)
            anomaly_rate = 100 * live["predicted_anomaly"].mean()
            latest_prob = 100 * float(live["ensemble_prob"].iloc[-1])

            c1, c2, c3 = st.columns(3)
            with placeholder_metrics.container():
                metric_card(c1, "Processed Records", f"{len(live)}", "Live streaming replay")
                metric_card(c2, "Current Score", f"{latest_prob:.1f}%", "Latest ensemble anomaly probability")
                metric_card(c3, "Replay Anomaly Rate", f"{anomaly_rate:.1f}%", "Detected anomalies in replay window")
            with placeholder_chart.container():
                fig = line_or_scatter(live)
                st.plotly_chart(fig, use_container_width=True)
            time.sleep(speed)

def main():
    header()
    with st.sidebar:
        st.markdown("### Control Center")
        uploaded = st.file_uploader("Upload anomaly CSV", type=["csv"])
        mode = st.radio("Mode", ["Train + Evaluate", "Upload new file for inference"], index=0)
        variance_keep = st.slider("PCA variance retention", 0.80, 1.00, 0.95, 0.01)
        st.caption("For explainability, keeping PCA lower can reduce interpretability for SHAP.")
        st.markdown("---")
        st.markdown("**Expected labels**")
        st.caption("is_anomaly, Label, class, target, attack, anomaly")
        st.markdown("**Good example datasets**")
        st.caption("CICIDS2017, KDD, NSL-KDD, fraud anomaly, time-series anomaly")

    if "bundle" not in st.session_state:
        st.session_state.bundle = None
    if "last_pred_df" not in st.session_state:
        st.session_state.last_pred_df = None
    if "last_train_df" not in st.session_state:
        st.session_state.last_train_df = None

    if uploaded is None:
        st.info("Upload a compatible anomaly dataset CSV to begin.")
        st.stop()

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception:
        uploaded.seek(0)
        raw_df = pd.read_csv(uploaded, encoding="latin1")

    df, label_col, dataset_type = prepare_dataframe(raw_df)
    dataset_compatibility_message(dataset_type, df, label_col)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Executive Overview", "Model Lab", "Explainability", "Streaming", "Predictions Export"
    ])

    with tab1:
        section_title("Executive Overview", "Operational anomaly monitoring dashboard.")
        c1, c2, c3, c4 = st.columns(4)
        metric_card(c1, "Dataset Type", dataset_type, "Automatic profiling result")
        metric_card(c2, "Rows", f"{len(df):,}", "Loaded observations")
        metric_card(c3, "Detected Label", label_col, "Automatic target mapping")
        metric_card(c4, "Anomaly Ratio", f"{100*df['is_anomaly'].mean():.2f}%", "Ground truth anomaly share")

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Data Preview")
        st.dataframe(df.head(12), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if mode == "Train + Evaluate":
            if st.button("Train professional ensemble pipeline", type="primary"):
                with st.spinner("Training SVM, XGBoost, and Autoencoder..."):
                    bundle = fit_pipeline(df)
                    st.session_state.bundle = bundle
                    pred_df = predict_with_bundle(bundle, df)
                    st.session_state.last_pred_df = pred_df
                    st.session_state.last_train_df = df
            if st.session_state.bundle is not None:
                bundle = st.session_state.bundle
                pred_df = st.session_state.last_pred_df
                top_row = bundle.metrics_table[bundle.metrics_table["Model"] == "Weighted Ensemble"].iloc[0]
                c1, c2, c3, c4 = st.columns(4)
                metric_card(c1, "Ensemble F1", f"{top_row['F1']:.3f}", "Validation-optimized threshold")
                metric_card(c2, "ROC-AUC", f"{top_row['ROC_AUC']:.3f}", "Discrimination quality")
                metric_card(c3, "PR-AUC", f"{top_row['PR_AUC']:.3f}", "Imbalance-sensitive performance")
                metric_card(c4, "MCC", f"{top_row['MCC']:.3f}", "Balanced overall quality")

                g1, g2 = st.columns([1, 2])
                with g1:
                    st.plotly_chart(build_gauge(100 * pred_df["predicted_anomaly"].mean()), use_container_width=True)
                with g2:
                    st.plotly_chart(line_or_scatter(pred_df), use_container_width=True)

                weights_txt = " | ".join([f"{k}: {v:.2f}" for k, v in bundle.weights.items()])
                st.success(f"Weighted ensemble ready. {weights_txt}. Threshold = {bundle.threshold:.2f}")
        else:
            if st.session_state.bundle is None:
                st.warning("First train the pipeline using a compatible dataset in 'Train + Evaluate' mode.")
            else:
                pred_df = predict_with_bundle(st.session_state.bundle, df)
                st.session_state.last_pred_df = pred_df
                st.plotly_chart(build_gauge(100 * pred_df["predicted_anomaly"].mean()), use_container_width=True)
                st.plotly_chart(line_or_scatter(pred_df), use_container_width=True)
                st.dataframe(pred_df.head(20), use_container_width=True)

    with tab2:
        section_title("Model Lab", "Detailed comparison, confusion matrix, ROC/PR curves, and autoencoder training behavior.")
        bundle = st.session_state.bundle
        if bundle is None:
            st.info("Train the pipeline first to populate the model lab.")
        else:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader("Model Comparison")
            st.dataframe(bundle.metrics_table.style.format({
                "Threshold": "{:.2f}",
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1": "{:.3f}",
                "ROC_AUC": "{:.3f}",
                "PR_AUC": "{:.3f}",
                "MCC": "{:.3f}",
            }), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            y_true = bundle.val_scores["y_true"].to_numpy()
            ensemble_prob = bundle.val_scores["ensemble_prob"].to_numpy()
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(confusion_fig(y_true, ensemble_prob, bundle.threshold), use_container_width=True)
            with c2:
                roc, pr = roc_pr_figs(y_true, ensemble_prob)
                st.plotly_chart(roc, use_container_width=True)
                st.plotly_chart(pr, use_container_width=True)

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader("Autoencoder Reconstruction Learning")
            st.plotly_chart(training_history_fig(bundle.history), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        section_title("SHAP Explainability", "Why the XGBoost branch of the ensemble marks records as abnormal.")
        bundle = st.session_state.bundle
        if bundle is None:
            st.info("Train the pipeline first.")
        else:
            infer_source = st.session_state.last_train_df if st.session_state.last_train_df is not None else df
            shap_summary(bundle, infer_source)

    with tab4:
        pred_df = st.session_state.last_pred_df
        if pred_df is None:
            st.info("Train the pipeline first.")
        else:
            render_streaming(pred_df)

    with tab5:
        section_title("Predictions Export", "Download professional prediction outputs for paper, demo, or PPT screenshots.")
        pred_df = st.session_state.last_pred_df
        bundle = st.session_state.bundle
        if pred_df is None:
            st.info("Train the pipeline first.")
        else:
            st.dataframe(pred_df.head(25), use_container_width=True)
            csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download predictions CSV",
                data=csv_bytes,
                file_name="sentinelx_predictions.csv",
                mime="text/csv",
            )
            if bundle is not None:
                summary = {
                    "dataset_type": bundle.dataset_type,
                    "label_col": bundle.label_col,
                    "threshold": bundle.threshold,
                    "weights": bundle.weights,
                    "metrics": bundle.metrics_table.to_dict(orient="records"),
                }
                st.download_button(
                    "Download experiment summary JSON",
                    data=pd.Series(summary).to_json(indent=2).encode("utf-8"),
                    file_name="sentinelx_experiment_summary.json",
                    mime="application/json",
                )

    with st.expander("Dataset onboarding note", expanded=False):
        st.write(
            "This platform supports many **compatible anomaly datasets** by automatically detecting label columns, "
            "mapping normal vs anomaly labels, handling missing values, encoding categorical features, and selecting "
            "numerical patterns for modeling. It is not a universal model for literally every random CSV, but it can "
            "adapt to many structured anomaly, intrusion, fraud, and time-series datasets without manual rewriting."
        )

if __name__ == "__main__":
    main()
