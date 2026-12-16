"""
Skrip reproducible untuk melatih model Gradient Boosting SeismoID,
mengekspor bobot pohon ke web/data.js, dan memverifikasi kesamaan
prediksi antara Python (scikit-learn) dan logika JavaScript.

Contoh penggunaan:
    python export_model.py --input archive.zip --output web/data.js
"""

from __future__ import annotations

import argparse
import json
import math
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

SEED = 42
THRESHOLD = 0.40


def load_aftershock_csv(source: Path) -> pd.DataFrame:
    if source.is_dir():
        return pd.read_csv(source / "aftershock_sequences.csv", low_memory=False)
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = [p for p in archive.namelist() if Path(p).name == "aftershock_sequences.csv"]
            if len(members) != 1:
                raise ValueError(f"Diharapkan 1 file aftershock_sequences.csv, ditemukan {len(members)}.")
            return pd.read_csv(BytesIO(archive.read(members[0])), low_memory=False)
    return pd.read_csv(source, low_memory=False)


def clean_events(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.drop_duplicates().copy()
    d["mainshock_id"] = d.mainshock_id.astype("string").str.strip().replace("", pd.NA)
    d = d.loc[d.mainshock_id.notna() & ~d.mainshock_id.duplicated(keep=False)].copy()
    d["time"] = pd.to_datetime(d.time, utc=True, format="mixed", errors="coerce")

    for col in ["mag", "depth_km", "latitude", "longitude", "prior_m45_30d", "aftershocks_m45_7d"]:
        d[col] = pd.to_numeric(d[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in ["province", "mag_type", "country"]:
        d[col] = d[col].str.strip().replace("", np.nan)
    for col in ["complete_7d", "prior_larger_30d"]:
        d[col] = d[col].astype("string").str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )

    d["latitude"] = d.latitude.where(d.latitude.between(-90, 90))
    d["longitude"] = d.longitude.where(d.longitude.between(-180, 180))

    count = d.aftershocks_m45_7d
    keep = (
        d.time.notna()
        & d.mag.ge(5.5)
        & d.country.eq("Indonesia")
        & d.prior_larger_30d.eq(False)
        & d.complete_7d.eq(True)
        & count.ge(0)
        & count.mod(1).eq(0)
    ).fillna(False)

    events = d.loc[keep].sort_values(["time", "mainshock_id"]).set_index("mainshock_id").copy()
    events["target_7d"] = events.aftershocks_m45_7d.gt(0).astype(int)
    return events


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame[["mag", "depth_km", "latitude", "longitude", "province"]].copy()
    depth = data.depth_km.where(data.depth_km.ge(0))
    data["depth_km"] = depth
    data["SeismicEnergyLog"] = 4.8 + 1.5 * data.mag
    data["ShallowQuakeIndex"] = data.mag.div(depth + 1)
    return data.drop(columns="mag")


def tree_to_nested_list(estimator, learning_rate: float):
    tree = estimator.tree_
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    value = tree.value

    def recurse(node_id: int):
        if children_left[node_id] == children_right[node_id]:
            return float(value[node_id][0, 0] * learning_rate)
        return [
            int(feature[node_id]),
            float(threshold[node_id]),
            recurse(int(children_left[node_id])),
            recurse(int(children_right[node_id])),
        ]

    return recurse(0)


def js_score_mirror(model_dict: dict, mag: float, depth: float, lat: float, lon: float, province: str) -> float:
    raw = [lat, lon, depth, 4.8 + 1.5 * mag, mag / (depth + 1.0)]
    feats = [(v - model_dict["center"][i]) / model_dict["scale"][i] for i, v in enumerate(raw)]
    feats += [1.0 if n == f"province_{province}" else 0.0 for n in model_dict["names"]]
    total = model_dict["base"]
    for tree in model_dict["trees"]:
        node = tree
        while isinstance(node, list):
            # Meniru perilaku Math.fround(...) di JavaScript (presisi float32 scikit-learn)
            fval = float(np.float32(feats[node[0]]))
            node = node[2] if fval <= node[1] else node[3]
        total += node
    return 1.0 / (1.0 + math.exp(-total))


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih dan ekspor model SeismoID ke web/data.js")
    parser.add_argument("--input", type=Path, default=Path("archive.zip"), help="Path ke archive.zip atau aftershock_sequences.csv")
    parser.add_argument("--output", type=Path, default=Path("web/data.js"), help="Path output file data.js")
    args = parser.parse_args()

    raw = load_aftershock_csv(args.input)
    events = clean_events(raw)

    cutoff = events.time.iloc[int(0.8 * len(events))]
    train = events.loc[events.time + pd.Timedelta(days=7) < cutoff].copy()
    test = events.loc[events.time >= cutoff].copy()
    assert train.time.max() + pd.Timedelta(days=7) < test.time.min()

    X_train_raw, X_test_raw = make_features(train), make_features(test)
    y_train, y_test = train.target_7d.copy(), test.target_7d.copy()

    continuous = ["latitude", "longitude", "depth_km", "SeismicEnergyLog", "ShallowQuakeIndex"]
    categorical = ["province"]
    preprocessor = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), continuous),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="Tidak diketahui"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )

    gb = GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.05, max_depth=2, min_samples_leaf=10, random_state=SEED
    )
    pipeline = make_pipeline(preprocessor, gb)
    pipeline.fit(X_train_raw, y_train)

    test_prob = pipeline.predict_proba(X_test_raw)[:, 1]
    test_pred = (test_prob >= THRESHOLD).astype(int)
    print(f"Train: {len(train)} | Test: {len(test)}")
    print(
        f"Test Metrics (threshold={THRESHOLD:.2f}) -> "
        f"ROC-AUC: {roc_auc_score(y_test, test_prob):.4f} | "
        f"Brier: {brier_score_loss(y_test, test_prob):.4f} | "
        f"Recall: {recall_score(y_test, test_pred):.4f} | "
        f"F1: {f1_score(y_test, test_pred):.4f}"
    )

    prep = pipeline.named_steps["columntransformer"]
    clf = pipeline.named_steps["gradientboostingclassifier"]
    scaler = prep.named_transformers_["num"].named_steps["robustscaler"]
    ohe = prep.named_transformers_["cat"].named_steps["onehotencoder"]

    p_prior = float(clf.init_.class_prior_[1])
    base_log_odds = math.log(p_prior / (1.0 - p_prior))
    trees = [tree_to_nested_list(est[0], clf.learning_rate) for est in clf.estimators_]
    province_names = [f"province_{cat}" for cat in ohe.categories_[0]]

    rows = [
        [
            t.strftime("%Y-%m-%d"),
            str(prov),
            round(float(lat), 4),
            round(float(lon), 4),
            round(float(mag), 2),
            round(float(depth), 3),
            int(after),
        ]
        for t, prov, lat, lon, mag, depth, after in zip(
            events.time,
            events.province,
            events.latitude,
            events.longitude,
            events.mag,
            events.depth_km,
            events.aftershocks_m45_7d,
        )
    ]

    model_payload = {
        "base": base_log_odds,
        "trees": trees,
        "center": [float(x) for x in scaler.center_],
        "scale": [float(x) for x in scaler.scale_],
        "names": province_names,
        "rows": rows,
    }

    # Uji kesamaan prediksi Python vs logika JavaScript pada seluruh data uji
    js_probs = np.array([
        js_score_mirror(model_payload, r.mag, r.depth_km, r.latitude, r.longitude, r.province)
        for r in test.itertuples()
    ])
    max_diff = float(np.max(np.abs(test_prob - js_probs)))
    assert max_diff < 1e-6, f"Perbedaan prediksi Python vs JS terlalu besar: {max_diff}"
    print(f"Verifikasi kesamaan Python vs JS lulus (max_abs_diff={max_diff:.2e})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("const model=" + json.dumps(model_payload, separators=(",", ":")) + ";", encoding="utf-8")
    print(f"Berhasil mengekspor model ke {args.output}")


if __name__ == "__main__":
    main()
