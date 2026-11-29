"""Recorded FinMind responses and a fake FinMind server, shared by the provider and card tests."""

import json
from pathlib import Path

from providers.finmind import FinmindProvider

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "finmind"
TOKEN = "test-token-not-real"
DATASETS = {
    "TaiwanStockInfo": "info",
    "TaiwanStockBalanceSheet": "balance",
    "TaiwanStockFinancialStatements": "income",
    "TaiwanStockPrice": "price",
    "TaiwanStockShareholding": "shares",
}
COVERED = ("2330", "8299")  # companies with recorded statements


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def reply(rows):
    return {"msg": "success", "status": 200, "data": rows}


class FakeFinmind:
    """Serves the recorded responses by dataset and stock id, and records every request."""

    def __init__(self, overrides=None, error=None):
        self.overrides = overrides or {}  # (dataset, stock_id) -> response, or an exception to raise
        self.error = error
        self.calls = []

    def __call__(self, dataset, params):
        stock_id = params.get("data_id")
        self.calls.append((dataset, stock_id, params))
        if self.error:
            raise self.error
        key = (dataset, stock_id)
        if key in self.overrides:
            outcome = self.overrides[key]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        if dataset == "TaiwanStockInfo":
            return load("info")
        if stock_id in COVERED:
            return load(f"{DATASETS[dataset]}_{stock_id}")
        return reply([])  # FinMind answers success with no rows for a company it does not have

    def datasets(self):
        return [dataset for dataset, _, _ in self.calls]


def make_finmind(overrides=None, error=None, **kwargs):
    fake = FakeFinmind(overrides, error)
    kwargs.setdefault("sleep", lambda seconds: None)
    return FinmindProvider(TOKEN, fetcher=fake, **kwargs), fake
