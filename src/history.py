import json
import os
from pathlib import Path
import sqlite3
from contextlib import contextmanager


def _database_path():
	local_app_data = os.getenv("LOCALAPPDATA")
	if local_app_data:
		data_dir = Path(local_app_data) / "FraudDetectionApp"
	else:
		data_dir = Path.home() / ".local" / "share" / "FraudDetectionApp"
	data_dir.mkdir(parents=True, exist_ok=True)
	return data_dir / "transaction_history.sqlite3"


def _connect():
	connection = sqlite3.connect(_database_path())
	connection.row_factory = sqlite3.Row
	connection.execute(
		"""
		CREATE TABLE IF NOT EXISTS transactions (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			transaction_date TEXT NOT NULL,
			created_at TEXT NOT NULL,
			amount_unit TEXT NOT NULL,
			amount REAL NOT NULL,
			transaction_type TEXT NOT NULL,
			is_suspicious INTEGER NOT NULL,
			flagged_count INTEGER NOT NULL,
			details TEXT NOT NULL
		)
		"""
	)
	columns = {
		row["name"]
		for row in connection.execute("PRAGMA table_info(transactions)")
	}
	if "currency" in columns and "amount_unit" not in columns:
		connection.execute(
			"ALTER TABLE transactions RENAME COLUMN currency TO amount_unit"
		)
	return connection


@contextmanager
def _connection():
	connection = _connect()
	try:
		with connection:
			yield connection
	finally:
		connection.close()


def add_transaction(record):
	with _connection() as connection:
		cursor = connection.execute(
			"""
			INSERT INTO transactions (
				transaction_date, created_at, amount_unit, amount,
				transaction_type, is_suspicious, flagged_count, details
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
			""",
			(
				record["transaction_date"],
				record["created_at"],
				record.get("unit", "PaySim dataset units"),
				record["amount"],
				record["transaction_type"],
				int(record["is_suspicious"]),
				record["flagged_count"],
				json.dumps(record, ensure_ascii=False),
			),
		)
		return cursor.lastrowid


def get_transactions():
	with _connection() as connection:
		rows = connection.execute(
			"""
			SELECT details FROM transactions
			ORDER BY transaction_date DESC, created_at DESC, id DESC
			""",
		).fetchall()
	return [json.loads(row["details"]) for row in rows]


def clear_transactions():
	with _connection() as connection:
		connection.execute("DELETE FROM transactions")
