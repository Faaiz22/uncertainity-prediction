from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataloader_layer import SurrogateDataBundle, prepare_surrogate_training_frame

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors

    HAS_RDKIT = True
except Exception:
    Chem = None
    DataStructs = None
    AllChem = None
    Descriptors = None
    Lipinski = None
    rdMolDescriptors = None
    HAS_RDKIT = False

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except Exception:
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LIGHTGBM = True
except Exception:
    LGBMClassifier = None
    LGBMRegressor = None
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor

    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    CatBoostRegressor = None
    HAS_CATBOOST = False


ARTIFACT_DIR = Path("artifacts")
FINGERPRINT_BITS = 1024


@dataclass
class TrainingArtifacts:
    artifact_path: str
    metadata_path: str
    summary: dict[str, Any]


def _fit_estimator(model: Any, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
    kwargs: dict[str, Any] = {}
    if sample_weight is not None:
        if hasattr(model, "named_steps"):
            last_step = list(model.named_steps.keys())[-1]
            kwargs[f"{last_step}__sample_weight"] = sample_weight
        else:
            kwargs["sample_weight"] = sample_weight
    model.fit(X, y, **kwargs)


def _safe_predict_proba(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    raw = np.asarray(model.predict(X), dtype=float)
    return 1.0 / (1.0 + np.exp(-raw))


def _mol_from_smiles(smiles: str, use_rdkit: bool | None = None):
    if use_rdkit is None:
        use_rdkit = HAS_RDKIT
    if not use_rdkit:
        return None
    return Chem.MolFromSmiles(str(smiles))


def _descriptor_vector(mol) -> np.ndarray:
    return np.asarray(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.HeavyAtomCount(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            Lipinski.FractionCSP3(mol),
            Lipinski.HeavyAtomCount(mol),
            rdMolDescriptors.CalcLabuteASA(mol),
            rdMolDescriptors.CalcChi0n(mol),
            rdMolDescriptors.CalcKappa2(mol),
            rdMolDescriptors.CalcNumHeteroatoms(mol),
        ],
        dtype=np.float32,
    )


def _fingerprint_array(mol, n_bits: int = FINGERPRINT_BITS) -> tuple[np.ndarray, Any]:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr, fp


def _fallback_descriptor_vector(smiles: str) -> np.ndarray:
    s = str(smiles)
    return np.asarray(
        [
            len(s),
            s.count("C"),
            s.count("N"),
            s.count("O"),
            s.count("S"),
            s.count("F") + s.count("Cl") + s.count("Br") + s.count("I"),
            sum(ch.isdigit() for ch in s),
            sum(ch.islower() for ch in s),
            s.count("(") + s.count(")"),
            s.count("=") + s.count("#"),
            s.count("[") + s.count("]"),
            s.count("@"),
            s.count("+") + s.count("-"),
            s.count("c"),
            s.count("n"),
            len(set(s)),
        ],
        dtype=np.float32,
    )


def _fallback_fingerprint_array(smiles: str, n_bits: int = FINGERPRINT_BITS) -> tuple[np.ndarray, np.ndarray]:
    s = str(smiles)
    arr = np.zeros((n_bits,), dtype=np.float32)
    tokens = [s[i : i + 2] for i in range(max(len(s) - 1, 1))]
    if len(s) == 1:
        tokens = [s]
    for token in tokens:
        bit = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % n_bits
        arr[bit] = 1.0
    return arr, arr.copy()


def build_feature_matrix(
    smiles_series: pd.Series,
    featurizer: str | None = None,
    scaffold_series: pd.Series | None = None,
) -> tuple[np.ndarray, list[Any], list[str]]:
    features: list[np.ndarray] = []
    fps: list[Any] = []
    valid_smiles: list[str] = []
    use_rdkit = (featurizer == "rdkit_morgan_plus") if featurizer is not None else HAS_RDKIT
    scaffold_freq = {}
    if scaffold_series is not None:
        scaffold_freq = scaffold_series.astype(str).value_counts().to_dict()

    for idx, smiles in enumerate(smiles_series.astype(str)):
        mol = _mol_from_smiles(smiles, use_rdkit=use_rdkit)
        if use_rdkit and mol is not None:
            desc = _descriptor_vector(mol)
            fp_arr, fp = _fingerprint_array(mol)
        else:
            desc = _fallback_descriptor_vector(smiles)
            fp_arr, fp = _fallback_fingerprint_array(smiles)
        scaffold_count = 1.0
        if scaffold_series is not None and idx < len(scaffold_series):
            scaffold_count = float(scaffold_freq.get(str(scaffold_series.iloc[idx]), 1))
        meta = np.asarray(
            [
                math.log1p(len(smiles)),
                math.log1p(scaffold_count),
                float(sum(ch.isalpha() for ch in smiles)) / max(len(smiles), 1),
                float(sum(ch.isdigit() for ch in smiles)) / max(len(smiles), 1),
            ],
            dtype=np.float32,
        )
        features.append(np.concatenate([desc, meta, fp_arr]).astype(np.float32))
        fps.append(fp)
        valid_smiles.append(smiles)

    if not features:
        raise ValueError("No valid SMILES could be featurized.")

    return np.vstack(features), fps, valid_smiles


def _nearest_neighbor_similarity(query_fp: Any, reference_fps: list[Any]) -> tuple[float, int]:
    if not reference_fps:
        return 0.0, -1
    if HAS_RDKIT and DataStructs is not None and hasattr(query_fp, "GetNumBits"):
        sims = DataStructs.BulkTanimotoSimilarity(query_fp, reference_fps)
        idx = int(np.argmax(sims))
        return float(sims[idx]), idx

    query_arr = np.asarray(query_fp, dtype=np.float32)
    sims: list[float] = []
    for ref_fp in reference_fps:
        ref_arr = np.asarray(ref_fp, dtype=np.float32)
        intersection = float(np.minimum(query_arr, ref_arr).sum())
        union = float(np.maximum(query_arr, ref_arr).sum())
        sims.append(0.0 if union == 0.0 else intersection / union)
    idx = int(np.argmax(sims))
    return float(sims[idx]), idx


def _model_registry() -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {
        "random_forest": {
            "reg": RandomForestRegressor(random_state=42, n_jobs=1),
            "clf": RandomForestClassifier(random_state=42, n_jobs=1, class_weight="balanced_subsample"),
            "params": {
                "n_estimators": [200, 400],
                "max_depth": [None, 8, 16],
                "min_samples_leaf": [1, 2, 4],
            },
        },
        "extra_trees": {
            "reg": ExtraTreesRegressor(random_state=42, n_jobs=1),
            "clf": ExtraTreesClassifier(random_state=42, n_jobs=1, class_weight="balanced"),
            "params": {
                "n_estimators": [200, 400],
                "max_depth": [None, 8, 16],
                "min_samples_leaf": [1, 2, 4],
            },
        },
        "elastic_logistic": {
            "reg": make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000, random_state=42)),
            "clf": make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, class_weight="balanced", random_state=42)),
            "params": {
                "reg__elasticnet__alpha": [0.001, 0.01, 0.1],
                "reg__elasticnet__l1_ratio": [0.2, 0.5, 0.8],
                "clf__logisticregression__C": [0.25, 1.0, 4.0],
            },
        },
    }
    if HAS_XGBOOST:
        registry["xgboost"] = {
            "reg": XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_estimators=400,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=1,
            ),
            "clf": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_estimators=400,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=1,
            ),
            "params": {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.8, 1.0]},
        }
    if HAS_LIGHTGBM:
        registry["lightgbm"] = {
            "reg": LGBMRegressor(random_state=42, n_estimators=400, learning_rate=0.05, verbosity=-1),
            "clf": LGBMClassifier(random_state=42, n_estimators=400, learning_rate=0.05, class_weight="balanced", verbosity=-1),
            "params": {"num_leaves": [15, 31, 63], "min_child_samples": [5, 10, 20], "subsample": [0.8, 1.0]},
        }
    if HAS_CATBOOST:
        registry["catboost"] = {
            "reg": CatBoostRegressor(verbose=False, random_state=42, loss_function="RMSE"),
            "clf": CatBoostClassifier(verbose=False, random_state=42, loss_function="Logloss"),
            "params": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1], "iterations": [200, 400]},
        }
    return registry


def _split_model_params(family: str, params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if family == "elastic_logistic":
        reg_params = {}
        clf_params = {}
        for key, value in params.items():
            if key.startswith("reg__"):
                reg_params[key[len("reg__") :]] = value
            elif key.startswith("clf__"):
                clf_params[key[len("clf__") :]] = value
        return reg_params, clf_params
    return params, params


def _calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float).clip(0.0, 1.0)
    if len(y_true) == 0:
        return {"brier": float("nan"), "ece": float("nan")}
    brier = float(np.mean((probs - y_true) ** 2))
    bins = np.linspace(0.0, 1.0, 6)
    ece = 0.0
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (probs >= left) & (probs < right if right < 1.0 else probs <= right)
        if mask.any():
            ece += abs(probs[mask].mean() - y_true[mask].mean()) * (mask.sum() / len(y_true))
    return {"brier": brier, "ece": float(ece)}


def _calibrate_probabilities(raw_probs: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> dict[str, Any]:
    raw_probs = np.asarray(raw_probs, dtype=float).clip(1e-5, 1.0 - 1e-5)
    y_true = np.asarray(y_true, dtype=int)
    if len(np.unique(y_true)) < 2:
        return {"method": "identity", "params": {}}
    logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
    calibrator = LogisticRegression(max_iter=1000, random_state=42)
    calibrator.fit(logits, y_true, sample_weight=sample_weight)
    return {
        "method": "platt",
        "coef": calibrator.coef_.astype(float).ravel().tolist(),
        "intercept": calibrator.intercept_.astype(float).ravel().tolist(),
    }


def apply_probability_calibration(raw_probs: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    raw_probs = np.asarray(raw_probs, dtype=float).clip(1e-5, 1.0 - 1e-5)
    if calibration.get("method") != "platt":
        return raw_probs
    coef = float(calibration.get("coef", [1.0])[0])
    intercept = float(calibration.get("intercept", [0.0])[0])
    logits = np.log(raw_probs / (1.0 - raw_probs))
    return 1.0 / (1.0 + np.exp(-(coef * logits + intercept)))


def _build_cv(groups: np.ndarray, n_splits: int = 5):
    unique_groups = pd.Series(groups).astype(str).nunique()
    if unique_groups >= n_splits:
        return GroupKFold(n_splits=n_splits)
    return KFold(n_splits=max(2, min(n_splits, len(groups))), shuffle=True, random_state=42)


def _cross_val_score_family(
    family: str,
    reg_model: Any,
    clf_model: Any,
    X: np.ndarray,
    y_reg: np.ndarray,
    y_clf_soft: np.ndarray,
    y_clf_hard: np.ndarray,
    reg_weight: np.ndarray,
    clf_weight: np.ndarray,
    groups: np.ndarray,
    param_samples: int = 6,
) -> tuple[dict[str, Any], pd.DataFrame]:
    registry = _model_registry()[family]
    sampler = list(ParameterSampler(registry["params"], n_iter=min(param_samples, max(1, param_samples)), random_state=42))
    if not sampler:
        sampler = [{}]
    splitter = _build_cv(groups)
    best_score = -float("inf")
    best_params: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []

    for candidate in sampler:
        reg_params, clf_params = _split_model_params(family, candidate)
        fold_scores: list[float] = []
        for fold_id, (train_idx, val_idx) in enumerate(splitter.split(X, y_clf_hard, groups)):
            reg_est = clone(reg_model).set_params(**reg_params)
            clf_est = clone(clf_model).set_params(**clf_params)
            _fit_estimator(reg_est, X[train_idx], y_reg[train_idx], reg_weight[train_idx])
            _fit_estimator(clf_est, X[train_idx], y_clf_hard[train_idx], clf_weight[train_idx])

            reg_pred = np.asarray(reg_est.predict(X[val_idx]), dtype=float)
            clf_prob = _safe_predict_proba(clf_est, X[val_idx])
            mae = mean_absolute_error(y_reg[val_idx], reg_pred)
            auc = roc_auc_score(y_clf_hard[val_idx], clf_prob) if len(np.unique(y_clf_hard[val_idx])) > 1 else 0.5
            score = auc - mae
            fold_scores.append(score)
            all_rows.append(
                {
                    "family": family,
                    "fold": fold_id,
                    "mae": float(mae),
                    "roc_auc": float(auc),
                    "score": float(score),
                    "params_json": json.dumps(candidate, sort_keys=True),
                }
            )
        mean_score = float(np.mean(fold_scores)) if fold_scores else -float("inf")
        if mean_score > best_score:
            best_score = mean_score
            best_params = candidate
    return {"family": family, "params": best_params, "score": best_score}, pd.DataFrame(all_rows)


def train_smiles_surrogate(
    table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    artifact_dir: str | Path = ARTIFACT_DIR,
) -> TrainingArtifacts:
    bundle: SurrogateDataBundle = prepare_surrogate_training_frame(table_path)
    df = bundle.deployment_frame.copy()

    featurizer_name = "rdkit_morgan_plus" if HAS_RDKIT else "hashed_smiles_tokens_plus"
    X, fps, valid_smiles = build_feature_matrix(df["canonical_smiles"], featurizer=featurizer_name, scaffold_series=df["scaffold_id"])
    df = df[df["canonical_smiles"].isin(valid_smiles)].copy().reset_index(drop=True)

    split = df["temporal_split"].astype(str).str.lower()
    train_mask = split.eq("train").to_numpy()
    calibration_mask = split.eq("val").to_numpy()
    holdout_mask = split.isin(["val", "test"]).to_numpy()
    if not train_mask.any():
        train_mask = np.ones(len(df), dtype=bool)
    if not calibration_mask.any():
        calibration_mask = holdout_mask.copy()
    if not calibration_mask.any():
        calibration_mask = train_mask.copy()

    y_reg = df["regression_target"].to_numpy(dtype=np.float32)
    y_clf_soft = df["classification_target_soft"].to_numpy(dtype=np.float32)
    y_clf_hard = (y_clf_soft >= 0.5).astype(np.int32)
    reg_weight = df["regression_train_weight"].fillna(1.0).to_numpy(dtype=np.float32)
    clf_weight = (
        df["classification_train_weight"].fillna(0.0).to_numpy(dtype=np.float32)
        + df["soft_activity_margin"].fillna(0.0).to_numpy(dtype=np.float32)
    )
    clf_weight = np.clip(clf_weight, 0.05, None)
    groups = df["scaffold_id"].astype(str).to_numpy()

    registry = _model_registry()
    tuning_rows: list[pd.DataFrame] = []
    best_candidates: list[dict[str, Any]] = []
    for family, spec in registry.items():
        candidate, rows = _cross_val_score_family(
            family=family,
            reg_model=spec["reg"],
            clf_model=spec["clf"],
            X=X[train_mask],
            y_reg=y_reg[train_mask],
            y_clf_soft=y_clf_soft[train_mask],
            y_clf_hard=y_clf_hard[train_mask],
            reg_weight=reg_weight[train_mask],
            clf_weight=clf_weight[train_mask],
            groups=groups[train_mask],
        )
        tuning_rows.append(rows)
        best_candidates.append(candidate)

    best_candidates = sorted(best_candidates, key=lambda item: item["score"], reverse=True)
    chosen = best_candidates[0] if best_candidates else {"family": "random_forest", "params": {}, "score": float("nan")}
    family = chosen["family"]
    reg_model = clone(registry[family]["reg"])
    clf_model = clone(registry[family]["clf"])
    reg_params, clf_params = _split_model_params(family, chosen["params"])
    reg_model.set_params(**reg_params)
    clf_model.set_params(**clf_params)

    _fit_estimator(reg_model, X[train_mask], y_reg[train_mask], reg_weight[train_mask])
    _fit_estimator(clf_model, X[train_mask], y_clf_hard[train_mask], clf_weight[train_mask])

    calibration_probs = _safe_predict_proba(clf_model, X[calibration_mask])
    calibration = _calibrate_probabilities(
        calibration_probs,
        y_clf_hard[calibration_mask],
        sample_weight=clf_weight[calibration_mask],
    )

    reference_fps = [fps[i] for i in range(len(fps)) if train_mask[i]]
    reference_uncertainty = df.loc[train_mask, "uncertainty_overall"].fillna(0.5).to_numpy(dtype=np.float32)
    reference_smiles = df.loc[train_mask, "canonical_smiles"].astype(str).tolist()
    reference_scaffolds = df.loc[train_mask, "scaffold_id"].astype(str).tolist()

    holdout_reg_pred = np.asarray(reg_model.predict(X[holdout_mask]), dtype=float) if holdout_mask.any() else np.asarray([], dtype=float)
    holdout_prob_raw = _safe_predict_proba(clf_model, X[holdout_mask]) if holdout_mask.any() else np.asarray([], dtype=float)
    holdout_prob = apply_probability_calibration(holdout_prob_raw, calibration) if holdout_mask.any() else np.asarray([], dtype=float)
    calibration_metrics = _calibration_metrics(y_clf_hard[holdout_mask], holdout_prob) if holdout_mask.any() else {"brier": float("nan"), "ece": float("nan")}

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "smiles_surrogate_bundle.joblib"
    metadata_path = artifact_dir / "smiles_surrogate_metadata.json"
    tuning_path = artifact_dir / "model_tuning_trace.csv"

    payload = {
        "reg_models": {family: reg_model},
        "clf_models": {family: clf_model},
        "reference_fps": reference_fps,
        "reference_uncertainty": reference_uncertainty,
        "reference_smiles": reference_smiles,
        "reference_scaffolds": reference_scaffolds,
        "train_bundle_summary": bundle.summary,
        "feature_dim": int(X.shape[1]),
        "featurizer": featurizer_name,
        "chosen_model_family": family,
        "chosen_model_params": chosen["params"],
        "probability_calibration": calibration,
        "scientific_context": {
            "primary_goal": "cross_kinase_generalization_and_off_target_reasoning",
            "serving_goal": "ligand_only_single_smiles_screening",
        },
        "holdout_calibration_metrics": calibration_metrics,
    }
    joblib.dump(payload, artifact_path)

    tuning_trace = pd.concat(tuning_rows, ignore_index=True) if tuning_rows else pd.DataFrame()
    tuning_trace.to_csv(tuning_path, index=False)

    summary = {
        "n_rows_used": int(len(df)),
        "n_train": int(train_mask.sum()),
        "n_eval": int(holdout_mask.sum()),
        "n_reference_smiles": int(len(reference_smiles)),
        "artifact_path": str(artifact_path),
        "chosen_model_family": family,
        "chosen_model_score": float(chosen.get("score", float("nan"))),
        "calibration_metrics": calibration_metrics,
    }
    metadata_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return TrainingArtifacts(str(artifact_path), str(metadata_path), summary)


def load_surrogate_bundle(artifact_path: str | Path = ARTIFACT_DIR / "smiles_surrogate_bundle.joblib") -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing surrogate artifact: {path}")
    return joblib.load(path)


def featurize_one_smiles(smiles: str) -> tuple[np.ndarray, Any]:
    artifact_path = Path(os.environ.get("KINASE_SURROGATE_BUNDLE", str(ARTIFACT_DIR / "smiles_surrogate_bundle.joblib")))
    featurizer = None
    if artifact_path.exists():
        try:
            bundle = joblib.load(artifact_path)
            featurizer = bundle.get("featurizer")
        except Exception:
            featurizer = None

    use_rdkit = (featurizer == "rdkit_morgan_plus") if featurizer is not None else HAS_RDKIT
    mol = _mol_from_smiles(smiles, use_rdkit=use_rdkit)
    if use_rdkit:
        if mol is None:
            raise ValueError("Invalid SMILES string.")
        desc = _descriptor_vector(mol)
        fp_arr, fp = _fingerprint_array(mol)
    else:
        if not str(smiles).strip():
            raise ValueError("Invalid SMILES string.")
        desc = _fallback_descriptor_vector(smiles)
        fp_arr, fp = _fallback_fingerprint_array(smiles)
    meta = np.asarray(
        [
            math.log1p(len(str(smiles))),
            math.log1p(1.0),
            float(sum(ch.isalpha() for ch in str(smiles))) / max(len(str(smiles)), 1),
            float(sum(ch.isdigit() for ch in str(smiles))) / max(len(str(smiles)), 1),
        ],
        dtype=np.float32,
    )
    return np.concatenate([desc, meta, fp_arr]).astype(np.float32).reshape(1, -1), fp
