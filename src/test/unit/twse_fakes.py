"""Recorded TWSE responses and a fake exchange, shared by the provider and card tests."""

import json
from pathlib import Path

from providers.twse import BASE_URL, DATASETS, TwseProvider

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "twse"
FILES = {
    "basic": "company_basic.json",
    "income": "income_general.json",
    "balance": "balance_general.json",
    "prices": "stock_day_all.json",
}
URL_TO_DATASET = {BASE_URL + path: name for name, path in DATASETS.items()}


def load_rows(dataset):
    return json.loads((FIXTURES / FILES[dataset]).read_text(encoding="utf-8"))


class FakeExchange:
    """Serves the recorded responses by URL and counts the requests."""

    def __init__(self, overrides=None):
        self.rows = {name: load_rows(name) for name in FILES}
        self.rows.update(overrides or {})
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        return self.rows[URL_TO_DATASET[url]]


def make_provider(overrides=None, **kwargs):
    exchange = FakeExchange(overrides)
    kwargs.setdefault("sleep", lambda seconds: None)
    return TwseProvider(fetcher=exchange, **kwargs), exchange


def basic_row(code, short, industry="24"):
    return {
        "公司代號": code,
        "公司名稱": short + "股份有限公司",
        "公司簡稱": short,
        "產業別": industry,
        "已發行普通股數或TDR原股發行股數": "1000000000",
    }
