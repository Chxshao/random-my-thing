import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import prepare_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILES = {
	"Isolation Forest": "isolation_forest",
	"Random Forest": "random_forest",
	"XGBoost": "xgboost",
	"Autoencoder": "autoencoder",
	"ANN": "ann",
}
MINIMUM_CONSENSUS_VOTES = 3


def available_models(model_dir=MODEL_DIR):
	model_dir = Path(model_dir)
	shared_paths = (model_dir / "scaler.pkl", model_dir / "feature_names.pkl")
	if not all(path.is_file() and path.stat().st_size > 0 for path in shared_paths):
		return []

	return [
		name
		for name, filename in MODEL_FILES.items()
		if any(
			(model_dir / f"{filename}{extension}").is_file()
			and (model_dir / f"{filename}{extension}").stat().st_size > 0
			for extension in (".pkl", ".keras")
		)
		and (
			(model_dir / f"{filename}.json").is_file()
			and (model_dir / f"{filename}.json").stat().st_size > 0
		)
	]


def load_model_artifact(model_name, model_dir=MODEL_DIR):
	if model_name not in MODEL_FILES:
		raise ValueError(f"Unsupported model: {model_name}")
	model_dir = Path(model_dir)
	filename = MODEL_FILES[model_name]
	metadata_path = model_dir / f"{filename}.json"
	model_path = next(
		(
			model_dir / f"{filename}{extension}"
			for extension in (".pkl", ".keras")
			if (model_dir / f"{filename}{extension}").is_file()
			and (model_dir / f"{filename}{extension}").stat().st_size > 0
		),
		None,
	)
	shared_paths = (model_dir / "scaler.pkl", model_dir / "feature_names.pkl")
	if model_path is None or not all(
		path.is_file() and path.stat().st_size > 0 for path in shared_paths
	):
		raise FileNotFoundError(f"Model artifacts are incomplete for {model_name}.")
	if not metadata_path.is_file() or metadata_path.stat().st_size == 0:
		raise FileNotFoundError(f"Model artifacts are incomplete for {model_name}.")
	if model_path.suffix == ".keras":
		from tensorflow import keras
		model = keras.models.load_model(model_path)
	else:
		model = joblib.load(model_path)
	with metadata_path.open(encoding="utf-8") as file:
		metadata = json.load(file)
	try:
		threshold = float(metadata["threshold"])
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"Invalid threshold metadata for {model_name}.") from error
	if not np.isfinite(threshold):
		raise ValueError(f"Invalid threshold metadata for {model_name}.")
	try:
		feature_version = int(metadata.get("feature_version", 1))
	except (TypeError, ValueError) as error:
		raise ValueError(f"Invalid feature version metadata for {model_name}.") from error
	try:
		score_sign = int(metadata.get("score_sign", -1 if model_name == "Isolation Forest" else 1))
	except (TypeError, ValueError) as error:
		raise ValueError(f"Invalid score sign metadata for {model_name}.") from error
	if score_sign not in (-1, 1):
		raise ValueError(f"Invalid score sign metadata for {model_name}.")
	decision_mode = metadata.get("decision_mode", "score_threshold")
	if decision_mode not in ("score_threshold", "balance_rule_only"):
		raise ValueError(f"Invalid decision mode metadata for {model_name}.")
	return {
		"model": model,
		"scaler": joblib.load(shared_paths[0]),
		"feature_names": joblib.load(shared_paths[1]),
		"threshold": threshold,
		"feature_version": feature_version,
		"score_sign": score_sign,
		"decision_mode": decision_mode,
		"model_name": model_name,
	}


def load_artifacts(model_dir=MODEL_DIR):
	model_dir = Path(model_dir)
	model_path = model_dir / "isolation_forest.pkl"
	scaler_path = model_dir / "scaler.pkl"
	features_path = model_dir / "feature_names.pkl"
	missing = [
		path.name
		for path in (model_path, scaler_path, features_path)
		if not path.is_file() or path.stat().st_size == 0
	]
	if missing:
		raise FileNotFoundError(
			"Missing model artifacts: " + ", ".join(missing)
		)

	return (
		joblib.load(model_path),
		joblib.load(scaler_path),
		joblib.load(features_path),
	)


def predict_transactions(transactions, model, scaler, feature_names):
	features = prepare_features(transactions).reindex(
		columns=feature_names,
		fill_value=0,
	)
	scaled_features = scaler.transform(features)
	predictions = model.predict(scaled_features)
	anomaly_scores = -model.decision_function(scaled_features)

	return pd.DataFrame(
		{
			"is_suspicious": predictions == -1,
			"anomaly_score": np.round(anomaly_scores, 6),
		},
		index=transactions.index,
	)


def predict_model_transactions(transactions, artifact):
	prepared = prepare_features(
		transactions, artifact.get("feature_version", 1)
	)
	rule_match = (
		(transactions["oldbalanceOrg"].to_numpy(dtype=float)
		 == transactions["amount"].to_numpy(dtype=float))
		& (transactions["newbalanceOrig"].to_numpy(dtype=float) == 0)
	)
	features = prepared.reindex(
		columns=artifact["feature_names"],
		fill_value=0,
	)
	scaled_features = artifact["scaler"].transform(features)
	model = artifact["model"]
	model_name = artifact["model_name"]

	if model_name == "Isolation Forest":
		scores = (
			model.decision_function(scaled_features)
			* artifact.get("score_sign", -1)
		)
	elif model_name == "Autoencoder":
		reconstructed = model.predict(scaled_features, verbose=0)
		scores = np.mean((scaled_features - reconstructed) ** 2, axis=1)
	elif model_name == "ANN":
		scores = model.predict(scaled_features, verbose=0).ravel()
	else:
		scores = model.predict_proba(scaled_features)[:, 1]

	model_score_suspicious = scores >= artifact["threshold"]
	if artifact.get("decision_mode", "score_threshold") == "balance_rule_only":
		is_suspicious = rule_match
		decision_source = np.where(rule_match, "balance_rule", "none")
	else:
		is_suspicious = model_score_suspicious
		decision_source = np.where(model_score_suspicious, "score_threshold", "none")

	return pd.DataFrame(
		{
			"is_suspicious": is_suspicious,
			"model_score_suspicious": model_score_suspicious,
			"rule_match": rule_match,
			"decision_source": decision_source,
			"score": np.round(scores, 6),
		},
		index=transactions.index,
	)


def predict_transaction_with_all_models(transaction, artifacts):
	if len(transaction) != 1:
		raise ValueError("Expected exactly one transaction for consensus prediction.")
	missing_models = [name for name in MODEL_FILES if name not in artifacts]
	if missing_models:
		raise ValueError(
			"Missing model artifacts: " + ", ".join(missing_models)
		)

	results = []
	for model_name in MODEL_FILES:
		artifact = artifacts[model_name]
		prediction = predict_model_transactions(transaction, artifact).iloc[0]
		results.append(
			{
				"model_name": model_name,
				"is_suspicious": bool(prediction["is_suspicious"]),
				"model_score_suspicious": bool(
					prediction["model_score_suspicious"]
				),
				"rule_match": bool(prediction["rule_match"]),
				"decision_source": str(prediction["decision_source"]),
				"decision_mode": artifact.get(
					"decision_mode", "score_threshold"
				),
				"score": float(prediction["score"]),
				"threshold": float(artifact["threshold"]),
				"score_kind": (
					"Reconstruction error"
					if model_name == "Autoencoder"
					else "Anomaly score"
					if model_name == "Isolation Forest"
					else "Model score"
				),
				"is_probability": model_name
				not in ("Isolation Forest", "Autoencoder"),
			}
		)
	return results


def consensus_from_results(results):
	flagged_count = sum(bool(result["is_suspicious"]) for result in results)
	return {
		"is_suspicious": flagged_count >= MINIMUM_CONSENSUS_VOTES,
		"flagged_count": flagged_count,
		"total_models": len(results),
		"minimum_votes": MINIMUM_CONSENSUS_VOTES,
	}
