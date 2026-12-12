import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

BASE = Path(__file__).parent
RESULTS_PATH = BASE / "experiment_results.json"
SEED = 42

df = pd.read_csv(BASE / "Churn_Modelling.csv").drop(columns=["RowNumber", "CustomerId", "Surname"])
df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
ohe = OneHotEncoder(sparse_output=False)
geo = pd.DataFrame(ohe.fit_transform(df[["Geography"]]), columns=ohe.get_feature_names_out(["Geography"]))
df = pd.concat([df.drop(columns=["Geography"]), geo], axis=1)

X, y = df.drop(columns=["Exited"]), df["Exited"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
scaler = StandardScaler().fit(X_train)
Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)


def metrics(probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_test, probs),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }


def train_ann(hidden=(64, 32), dropout=0.2, class_weight=None, seed=SEED):
    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.layers.Input(shape=(Xtr.shape[1],))]
    for units in hidden:
        layers.append(tf.keras.layers.Dense(units, activation="relu"))
        if dropout:
            layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="binary_crossentropy")
    model.fit(
        Xtr, y_train, validation_split=0.2, epochs=100, batch_size=32, verbose=0,
        class_weight=class_weight,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
    )
    return model.predict(Xte, verbose=0).ravel()


def load_results():
    return json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}


def run_stage(name, fn):
    results = load_results()
    if name in results:
        return
    results[name] = fn()
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"finished: {name}", flush=True)


def stage_baselines():
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    return {n: metrics(m.fit(Xtr, y_train).predict_proba(Xte)[:, 1]) for n, m in models.items()}


def stage_ann_variants():
    pos_weight = {0: 1.0, 1: float((y_train == 0).sum() / (y_train == 1).sum())}
    configs = {
        "ANN 32 (shallow)": dict(hidden=(32,)),
        "ANN 64-32, dropout 0.2 (chosen)": dict(hidden=(64, 32)),
        "ANN 64-32, no dropout": dict(hidden=(64, 32), dropout=0),
        "ANN 128-64-32, dropout 0.2": dict(hidden=(128, 64, 32)),
        "ANN 64-32, class weights": dict(hidden=(64, 32), class_weight=pos_weight),
    }
    return {n: metrics(train_ann(**cfg)) for n, cfg in configs.items()}


def stage_seeds():
    aucs = [metrics(train_ann(seed=s))["auc"] for s in range(5)]
    return {"aucs": aucs, "mean": float(np.mean(aucs)), "std": float(np.std(aucs))}


def stage_shipped_model():
    model = tf.keras.models.load_model(BASE / "model.h5", compile=False)
    with open(BASE / "standard_scaler.pkl", "rb") as f:
        shipped_scaler = pickle.load(f)
    probs = model.predict(shipped_scaler.transform(X_test), verbose=0).ravel()

    sweep = {f"{t:.2f}": metrics(probs, t) for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)}

    rng = np.random.default_rng(SEED)
    base_auc = roc_auc_score(y_test, probs)
    groups = {c: [c] for c in X_test.columns if not c.startswith("Geography_")}
    groups["Geography"] = [c for c in X_test.columns if c.startswith("Geography_")]
    importance = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(10):
            shuffled = X_test.copy()
            shuffled[cols] = X_test[cols].to_numpy()[rng.permutation(len(X_test))]
            p = model.predict(shipped_scaler.transform(shuffled), verbose=0).ravel()
            drops.append(base_auc - roc_auc_score(y_test, p))
        importance[name] = float(np.mean(drops))
    return {"threshold_sweep": sweep, "permutation_importance": importance, "auc": base_auc}


def stage_segments():
    full = pd.read_csv(BASE / "Churn_Modelling.csv")
    out = {}
    out["NumOfProducts"] = full.groupby("NumOfProducts").Exited.mean().to_dict()
    out["Geography"] = full.groupby("Geography").Exited.mean().to_dict()
    out["Gender"] = full.groupby("Gender").Exited.mean().to_dict()
    out["IsActiveMember"] = full.groupby("IsActiveMember").Exited.mean().to_dict()
    age_bins = pd.cut(full.Age, [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", "61+"])
    out["AgeBand"] = full.groupby(age_bins, observed=True).Exited.mean().to_dict()
    return {k: {str(a): float(b) for a, b in v.items()} for k, v in out.items()}


if __name__ == "__main__":
    for stage_name, stage_fn in [
        ("segments", stage_segments),
        ("baselines", stage_baselines),
        ("shipped_model", stage_shipped_model),
        ("seeds", stage_seeds),
        ("ann_variants", stage_ann_variants),
    ]:
        run_stage(stage_name, stage_fn)
