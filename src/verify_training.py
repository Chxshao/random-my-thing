import argparse
import json
from pathlib import Path

from src.predict import MODEL_DIR, MODEL_FILES
from src.train_models import DATA_PATH, PROJECT_ROOT, _sha256_file


def _verify_hash(path, expected, description):
	if not path.is_file():
		raise FileNotFoundError(f"Missing {description}: {path}")
	actual = _sha256_file(path)
	if actual != expected:
		raise ValueError(f"SHA-256 mismatch for {description}: {path}")


def verify_training(model_dir=MODEL_DIR, dataset_path=DATA_PATH, require_all_rows=False):
	model_dir = Path(model_dir)
	dataset_path = Path(dataset_path)
	manifest_path = model_dir / "training_manifest.json"
	if not manifest_path.is_file():
		raise FileNotFoundError(
			"Training manifest not found. Retrain the models to record "
			"the dataset hash and training provenance."
		)
	with manifest_path.open(encoding="utf-8") as file:
		manifest = json.load(file)

	dataset = manifest["dataset"]
	recorded_dataset_path = Path(dataset["path"])
	if not recorded_dataset_path.is_absolute():
		recorded_dataset_path = PROJECT_ROOT / recorded_dataset_path
	if recorded_dataset_path.resolve() != dataset_path.resolve():
		raise ValueError(
			"The manifest references a different training-data path: "
			f"{recorded_dataset_path}"
		)
	_verify_hash(dataset_path, dataset["sha256"], "training dataset")
	if dataset_path.stat().st_size != dataset["bytes"]:
		raise ValueError("Training dataset file size does not match the manifest.")
	if require_all_rows and dataset["row_selection"] != "all_rows":
		raise ValueError(
			"The models were trained on a sample of "
			f"{dataset['rows_used']:,} rows, not the full dataset."
		)

	models = manifest["models"]
	if set(models) != set(MODEL_FILES):
		raise ValueError("The manifest does not contain exactly all five models.")
	for name, artifact in models.items():
		filename = artifact["file"]
		if Path(filename).name != filename:
			raise ValueError(f"Invalid artifact filename for {name}.")
		_verify_hash(model_dir / filename, artifact["sha256"], f"{name} model")
		metadata_filename = artifact.get("metadata_file")
		metadata_hash = artifact.get("metadata_sha256")
		if (metadata_filename is None) != (metadata_hash is None):
			raise ValueError(f"Incomplete metadata checksum for {name}.")
		if metadata_filename is not None:
			if Path(metadata_filename).name != metadata_filename:
				raise ValueError(f"Invalid metadata filename for {name}.")
			_verify_hash(
				model_dir / metadata_filename,
				metadata_hash,
				f"{name} metadata",
			)

	for name, artifact in manifest["shared_artifacts"].items():
		filename = artifact["file"]
		if Path(filename).name != filename:
			raise ValueError(f"Invalid shared artifact filename for {name}.")
		_verify_hash(model_dir / filename, artifact["sha256"], name)

	for filename, expected_hash in manifest["reports"].items():
		if Path(filename).name != filename:
			raise ValueError(f"Invalid report filename: {filename}")
		_verify_hash(model_dir / filename, expected_hash, filename)

	source_paths = {
		"train_models.py": PROJECT_ROOT / "src" / "train_models.py",
		"preprocessing.py": PROJECT_ROOT / "src" / "preprocessing.py",
		"predict.py": PROJECT_ROOT / "src" / "predict.py",
	}
	for name, expected_hash in manifest["source_sha256"].items():
		if name not in source_paths:
			raise ValueError(f"Unexpected source file in manifest: {name}")
		_verify_hash(source_paths[name], expected_hash, f"source file {name}")

	if require_all_rows and dataset["rows_used"] != dataset["rows_in_file"]:
		raise ValueError(
			"Manifest row counts disagree: the recorded training row count "
			"does not cover the full dataset."
		)
	return manifest


def main():
	parser = argparse.ArgumentParser(
		description="Verify trained model provenance and SHA-256 checksums."
	)
	parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
	parser.add_argument("--data-path", type=Path, default=DATA_PATH)
	parser.add_argument(
		"--require-all-rows",
		action="store_true",
		help="Fail unless all rows from the dataset were used.",
	)
	args = parser.parse_args()

	manifest = verify_training(
		args.model_dir,
		args.data_path,
		require_all_rows=args.require_all_rows,
	)
	print(f"Verified training run: {manifest['trained_at_utc']}")
	print(f"Dataset: {manifest['dataset']['path']}")
	print(f"SHA-256: {manifest['dataset']['sha256']}")
	rows_in_file = manifest["dataset"]["rows_in_file"]
	if rows_in_file is None:
		print(f"Rows used: {manifest['dataset']['rows_used']:,} (source total unknown)")
	else:
		print(f"Rows used: {manifest['dataset']['rows_used']:,} / {rows_in_file:,}")
	print(f"Row selection: {manifest['dataset']['row_selection']}")
	print("Verified all five model files, shared artifacts, reports, and source hashes.")


if __name__ == "__main__":
	main()
