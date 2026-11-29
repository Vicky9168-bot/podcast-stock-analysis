"""Recorded FMP responses and a fake FMP server, shared by the provider and card tests."""

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from providers.fmp import FmpNotCovered, FmpProvider

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "fmp"
# (endpoint, symbol) -> recorded response. Symbols without a file behave like the free plan: not covered.
FILES = {
    ("profile", "NVDA"): "nvda_profile.json",
    ("income-statement", "NVDA"): "nvda_income.json",
    ("balance-sheet-statement", "NVDA"): "nvda_balance.json",
    ("profile", "MSFT"): "msft_profile.json",
    ("income-statement", "MSFT"): "msft_income.json",
    ("balance-sheet-statement", "MSFT"): "msft_balance.json",
    ("profile", "TSLA"): "tsla_profile.json",
    ("income-statement", "TSLA"): "tsla_income.json",
    ("balance-sheet-statement", "TSLA"): "tsla_balance.json",
    ("profile", "JPM"): "jpm_profile.json",
    ("profile", "TSM"): "tsm_profile.json",
    ("income-statement", "TSM"): "tsm_income.json",
}
API_KEY = "test-key-not-real"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeFmp:
    """Serves the recorded responses by endpoint and symbol, and records every request."""

    def __init__(self, overrides=None, error=None):
        self.overrides = overrides or {}  # (endpoint, symbol) -> response, or an exception to raise
        self.error = error
        self.calls = []

    def __call__(self, url):
        parsed = urlparse(url)
        endpoint = parsed.path.rsplit("/", 1)[-1]
        symbol = parse_qs(parsed.query)["symbol"][0]
        self.calls.append((endpoint, symbol))
        if self.error:
            raise self.error
        key = (endpoint, symbol)
        outcome = self.overrides[key] if key in self.overrides else None
        if outcome is None:
            if key not in FILES:
                raise FmpNotCovered(symbol)
            return load(FILES[key])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_fmp(overrides=None, error=None, **kwargs):
    fake = FakeFmp(overrides, error)
    kwargs.setdefault("sleep", lambda seconds: None)
    return FmpProvider(API_KEY, fetcher=fake, **kwargs), fake
