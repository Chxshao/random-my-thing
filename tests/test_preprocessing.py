import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.predict import predict_model_transactions
from src.preprocessing import BALANCE_RULE_FEATURE, prepare_features
from src.train_models import (
	_best_score_sign,
	_decision_metrics,
	_first_rows,
	_population_weights,
	_threshold_for_recall,
)


class IdentityScaler:
	def transform(self, features):
		return features.to_numpy()


class FixedIsolationScore:
	def decision_function(self, features):
		return np.ones(len(features))


class PrepareFeaturesTests(unittest.TestCase):
	def setUp(self):
		self.transactions = pd.DataFrame(
			{
				"type": ["TRANSFER"],
				"amount": [1000.0],
				"oldbalanceOrg": [1000.0],
				"newbalanceOrig": [0.0],
				"oldbalanceDest": [0.0],
				"newbalanceDest": [1000.0],
			}
		)

	def test_feature_version_two_log_transforms_skewed_money_values(self):
		features = prepare_features(self.transactions, feature_version=2)

		self.assertAlmostEqual(features.loc[0, "amount"], np.log1p(1000))
		self.assertAlmostEqual(features.loc[0, "orig_diff"], np.log1p(1000))
		self.assertTrue(np.isfinite(features.to_numpy()).all())

	def test_feature_version_three_adds_balance_rule_feature(self):
		features = prepare_features(self.transactions, feature_version=3)

		self.assertEqual(features.loc[0, BALANCE_RULE_FEATURE], 1)

	def test_feature_version_one_preserves_legacy_values(self):
		features = prepare_features(self.transactions)

		self.assertEqual(features.loc[0, "amount"], 1000)
		self.assertEqual(features.loc[0, "orig_diff"], 1000)

	def test_feature_version_two_rejects_negative_money_values(self):
		transactions = self.transactions.copy()
		transactions.loc[0, "amount"] = -1

		with self.assertRaisesRegex(ValueError, "must be non-negative"):
			prepare_features(transactions, feature_version=2)

	def test_score_sign_is_selected_without_using_test_data(self):
		labels = np.array([0, 0, 1, 1])

		self.assertEqual(
			_best_score_sign(labels, np.array([0.1, 0.2, 0.8, 0.9])), 1
		)
		self.assertEqual(
			_best_score_sign(labels, np.array([-0.1, -0.2, -0.8, -0.9])), -1
		)

	def test_threshold_for_recall_uses_validation_positives(self):
		threshold = _threshold_for_recall(
			np.array([0, 0, 1, 1]),
			np.array([0.2, 0.3, 0.4, 0.8]),
			0.75,
		)

		self.assertEqual(threshold, 0.4)

	def test_threshold_for_recall_requires_positive_rows(self):
		with self.assertRaisesRegex(ValueError, "without positive validation rows"):
			_threshold_for_recall(
				np.array([0, 0]),
				np.array([0.2, 0.3]),
				0.9,
			)

	def test_decision_metrics_report_counts_and_f1(self):
		metrics = _decision_metrics(
			np.array([0, 0, 1, 1]),
			np.array([0, 1, 1, 0]),
		)

		self.assertEqual(
			(metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]),
			(1, 1, 1, 1),
		)
		self.assertAlmostEqual(metrics["precision"], 0.5)
		self.assertAlmostEqual(metrics["recall"], 0.5)
		self.assertAlmostEqual(metrics["f1_score"], 0.5)

	def test_population_weights_restore_source_class_ratio(self):
		weights = _population_weights(
			np.array([0, 0, 1]),
			{0: 900, 1: 100},
			{"normal": 2, "fraud": 1},
		)

		np.testing.assert_allclose(weights, [450, 450, 100])

	def test_hybrid_vote_uses_rule_and_keeps_model_score_advisory(self):
		features = prepare_features(self.transactions, feature_version=3)
		artifact = {
			"model": FixedIsolationScore(),
			"scaler": IdentityScaler(),
			"feature_names": features.columns.tolist(),
			"threshold": 0.5,
			"feature_version": 3,
			"score_sign": 1,
			"decision_mode": "balance_rule_only",
			"model_name": "Isolation Forest",
		}

		flagged = predict_model_transactions(self.transactions, artifact).iloc[0]
		normal = self.transactions.copy()
		normal.loc[0, "newbalanceOrig"] = 100
		not_flagged = predict_model_transactions(normal, artifact).iloc[0]

		self.assertTrue(flagged["is_suspicious"])
		self.assertTrue(flagged["model_score_suspicious"])
		self.assertTrue(flagged["rule_match"])
		self.assertEqual(flagged["decision_source"], "balance_rule")
		self.assertFalse(not_flagged["is_suspicious"])
		self.assertTrue(not_flagged["model_score_suspicious"])


class FirstRowsSelectionTests(unittest.TestCase):
	def test_first_rows_keeps_file_order_and_reports_prefix_and_full_labels(self):
		frame = pd.DataFrame(
			{
				"type": ["PAYMENT", "TRANSFER", "CASH_OUT", "PAYMENT"],
				"amount": [10.0, 20.0, 30.0, 40.0],
				"oldbalanceOrg": [100.0, 20.0, 30.0, 40.0],
				"newbalanceOrig": [90.0, 0.0, 0.0, 0.0],
				"oldbalanceDest": [0.0, 0.0, 0.0, 0.0],
				"newbalanceDest": [10.0, 20.0, 30.0, 40.0],
				"isFraud": [0, 1, 0, 1],
			}
		)
		with TemporaryDirectory() as temporary_directory:
			data_path = Path(temporary_directory) / "transactions.csv"
			frame.to_csv(data_path, index=False)
			with patch("src.train_models.DATA_PATH", data_path):
				data, rows_in_file, prefix_counts, full_counts = _first_rows(3)

		self.assertEqual(data["amount"].tolist(), [10.0, 20.0, 30.0])
		self.assertEqual(rows_in_file, 4)
		self.assertEqual(prefix_counts, {0: 2, 1: 1})
		self.assertEqual(full_counts, {0: 2, 1: 2})

	def test_first_rows_rejects_a_request_larger_than_the_file(self):
		frame = pd.DataFrame(
			{
				"type": ["PAYMENT"],
				"amount": [10.0],
				"oldbalanceOrg": [20.0],
				"newbalanceOrig": [10.0],
				"oldbalanceDest": [0.0],
				"newbalanceDest": [10.0],
				"isFraud": [0],
			}
		)
		with TemporaryDirectory() as temporary_directory:
			data_path = Path(temporary_directory) / "transactions.csv"
			frame.to_csv(data_path, index=False)
			with patch("src.train_models.DATA_PATH", data_path):
				with self.assertRaisesRegex(ValueError, "contains only 1 rows"):
					_first_rows(2)


if __name__ == "__main__":
	unittest.main()
