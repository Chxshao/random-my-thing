import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.predict import (
	MODEL_DIR,
	MODEL_FILES,
	available_models,
	consensus_from_results,
	load_model_artifact,
	predict_model_transactions,
	predict_transaction_with_all_models,
)
class TransactionInput(BaseModel):
	model_config = ConfigDict(populate_by_name=True)

	type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
	amount: float = Field(ge=0)
	oldbalance_org: float = Field(alias="oldbalanceOrg", ge=0)
	newbalance_orig: float = Field(alias="newbalanceOrig", ge=0)
	oldbalance_dest: float = Field(alias="oldbalanceDest", ge=0)
	newbalance_dest: float = Field(alias="newbalanceDest", ge=0)

	@field_validator(
		"amount",
		"oldbalance_org",
		"newbalance_orig",
		"oldbalance_dest",
		"newbalance_dest",
	)
	@classmethod
	def require_finite_values(cls, value: float) -> float:
		if not np.isfinite(value):
			raise ValueError("Transaction values must be finite numbers.")
		return value


class PredictionRequest(BaseModel):
	model_name: str
	transaction: TransactionInput


class ConsensusPredictionRequest(BaseModel):
	transaction: TransactionInput


app = FastAPI(
	title="Fraud Detection API",
	description="Inference API for the trained transaction-fraud detection models.",
	version="1.0.0",
)

configured_origins = [
	origin.strip()
	for origin in os.getenv("FRAUD_CORS_ORIGINS", "").split(",")
	if origin.strip()
]
app.add_middleware(
	CORSMiddleware,
	allow_origins=configured_origins,
	allow_origin_regex=(
		None
		if configured_origins
		else r"https?://(?:localhost|127(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?::\d+)?"
	),
	allow_methods=["GET", "POST"],
	allow_headers=["Content-Type"],
)


@lru_cache(maxsize=len(MODEL_FILES))
def _cached_model_artifact(model_name: str) -> dict:
	return load_model_artifact(model_name)


@app.get("/api/health")
def health():
	models = available_models()
	all_models_available = set(models) == set(MODEL_FILES)
	return {
		"status": "ok" if all_models_available else "incomplete_models",
		"models_available": len(models),
	}


@app.get("/api/models")
def list_models():
	models = available_models()
	recommendation_path = MODEL_DIR / "recommendation.json"
	recommended_model = None
	if recommendation_path.is_file():
		with recommendation_path.open(encoding="utf-8") as file:
			recommended_model = json.load(file).get("model")

	return {
		"models": [
			{
				"name": name,
				"recommended": name == recommended_model,
				"score_kind": (
					"Anomaly score"
					if name in ("Isolation Forest", "Autoencoder")
					else "Model score"
				),
				"decision_mode": (
					"score_threshold"
				),
			}
			for name in models
		]
	}


@app.get("/api/metrics")
def get_metrics():
	metrics_path = MODEL_DIR / "metrics.csv"
	if not metrics_path.is_file():
		return {"metrics": []}
	metrics = pd.read_csv(metrics_path)
	metrics = metrics.replace({np.nan: None})
	records = metrics.to_dict(orient="records")
	recommendation_path = MODEL_DIR / "recommendation.json"
	if recommendation_path.is_file():
		with recommendation_path.open(encoding="utf-8") as file:
			recommendation = json.load(file)
		for record in records:
			if record["model"] == recommendation.get("model"):
				record["validation_auc_pr"] = recommendation.get(
					"validation_auc_pr"
				)
				record["validation_auc_roc"] = recommendation.get(
					"validation_auc_roc"
				)
				break
	return {"metrics": records}


@app.post("/api/predict")
def predict(request: PredictionRequest):
	if request.model_name not in available_models():
		raise HTTPException(
			status_code=404,
			detail=f"Model is not available: {request.model_name}",
		)
	try:
		artifact = _cached_model_artifact(request.model_name)
		transaction = pd.DataFrame([request.transaction.model_dump(by_alias=True)])
		result = predict_model_transactions(transaction, artifact).iloc[0]
	except (FileNotFoundError, ValueError) as error:
		raise HTTPException(status_code=503, detail=str(error)) from error

	score_kind = (
		"Reconstruction error"
		if request.model_name == "Autoencoder"
		else "Anomaly score"
		if request.model_name == "Isolation Forest"
		else "Model score"
	)
	return {
		"model_name": request.model_name,
		"is_suspicious": bool(result["is_suspicious"]),
		"model_score_suspicious": bool(result["model_score_suspicious"]),
		"rule_match": bool(result["rule_match"]),
		"decision_source": str(result["decision_source"]),
		"score": float(result["score"]),
		"threshold": float(artifact["threshold"]),
		"decision_mode": artifact["decision_mode"],
		"score_kind": score_kind,
		"is_probability": request.model_name
		not in ("Isolation Forest", "Autoencoder"),
	}


@app.post("/api/predict-all")
def predict_all(request: ConsensusPredictionRequest):
	model_names = available_models()
	missing_models = [name for name in MODEL_FILES if name not in model_names]
	if missing_models:
		raise HTTPException(
			status_code=503,
			detail=(
				"All five trained models are required for consensus prediction. "
				"Unavailable: " + ", ".join(missing_models)
			),
		)
	try:
		artifacts = {
			model_name: _cached_model_artifact(model_name)
			for model_name in MODEL_FILES
		}
		transaction = pd.DataFrame(
			[request.transaction.model_dump(by_alias=True)]
		)
		results = predict_transaction_with_all_models(transaction, artifacts)
	except (FileNotFoundError, ValueError) as error:
		raise HTTPException(status_code=503, detail=str(error)) from error

	consensus = consensus_from_results(results)
	return {
		"is_suspicious": consensus["is_suspicious"],
		"conclusion": (
			"majority_risk"
			if consensus["is_suspicious"]
			else "insufficient_consensus"
		),
		"flagged_count": consensus["flagged_count"],
		"total_models": consensus["total_models"],
		"minimum_votes": consensus["minimum_votes"],
		"results": results,
	}


@app.get("/", include_in_schema=False)
def api_home():
	return {"message": "Fraud Detection API is running.", "docs": "/docs"}
