import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.main import WEB_DIR, create_app
from services.storage import Storage


def make_service(tmp_path):
    return SimpleNamespace(storage=Storage(":memory:"), output_dir=tmp_path / "output", shutdown=lambda: None)


@pytest.fixture
def web_dir(tmp_path):
    folder = tmp_path / "web"
    folder.mkdir()
    (folder / "index.html").write_text("<!doctype html><title>首頁</title>", encoding="utf-8")
    (folder / "app.js").write_text("console.log('hi')", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    return folder


@pytest.fixture
def client(tmp_path, web_dir):
    with TestClient(create_app(make_service(tmp_path), web_dir=web_dir)) as test_client:
        yield test_client


# ---------------------------------------------------------------- serving the files
def test_root_serves_the_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "首頁" in response.text


def test_assets_are_served_with_their_types(client):
    response = client.get("/app.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]


def test_api_routes_win_over_the_static_files(client):
    response = client.get("/api/episodes")
    assert response.status_code == 200
    assert response.json() == []


def test_missing_file_is_not_found(client):
    assert client.get("/nope.js").status_code == 404


@pytest.mark.parametrize("path", ["/../secret.txt", "/..%2fsecret.txt", "/%2e%2e/secret.txt", "/%2e%2e%2fsecret.txt"])
def test_files_outside_the_web_folder_are_never_served(client, path):
    response = client.get(path)
    assert response.status_code == 404
    assert "do not serve" not in response.text


def test_without_a_web_folder_only_the_api_is_served(tmp_path):
    with TestClient(create_app(make_service(tmp_path), web_dir=tmp_path / "missing")) as client:
        assert client.get("/").status_code == 404
        assert client.get("/api/episodes").status_code == 200


def test_the_real_page_is_served_by_default(tmp_path):
    with TestClient(create_app(make_service(tmp_path))) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "財經 Podcast 分析" in response.text
        assert client.get("/app.js").status_code == 200
        assert client.get("/app.css").status_code == 200


# ---------------------------------------------------------------- the page's own files
INDEX = (WEB_DIR / "index.html").read_text(encoding="utf-8")
SCRIPT = (WEB_DIR / "app.js").read_text(encoding="utf-8")


def test_the_page_links_only_files_that_exist():
    for reference in re.findall(r'(?:href|src)="([^"]+)"', INDEX):
        assert not reference.startswith(("http:", "https:", "//")), f"{reference} would load from the internet"
        assert (WEB_DIR / reference).is_file(), f"index.html refers to missing {reference}"


def test_every_element_the_script_looks_up_exists_in_the_page():
    wanted = set(re.findall(r'\$\("([\w-]+)"\)', SCRIPT)) | set(re.findall(r'getElementById\("([\w-]+)"\)', SCRIPT))
    present = set(re.findall(r'\bid="([\w-]+)"', INDEX))
    assert wanted, "the script looks up no elements; the pattern is probably out of date"
    assert wanted <= present, f"missing from index.html: {sorted(wanted - present)}"


@pytest.mark.parametrize("unsafe", [".innerHTML", ".outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function("])
def test_script_never_turns_server_text_into_markup_or_code(unsafe):
    # Titles, Claude's judgments and the transcript are shown on the page; they must stay text.
    assert unsafe not in SCRIPT


def test_script_has_valid_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "--check", str(WEB_DIR / "app.js")], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_page_declares_its_language_and_a_viewport():
    assert '<html lang="zh-Hant">' in INDEX
    assert 'name="viewport"' in INDEX


# ---------------------------------------------------------------- how a card's numbers read
RENDER_HARNESS = r"""
const fs = require("fs"), vm = require("vm");
class Node_ {
  constructor(tag) { this.tag = tag; this.children = []; this.className = ""; this.attrs = {}; this.hidden = false; }
  append(...kids) { this.children.push(...kids); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener() {}
  get textContent() { return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join(" "); }
}
const sandbox = {
  document: { createElement: (t) => new Node_(t), createTextNode: (s) => String(s), getElementById: () => new Node_("x") },
  window: { addEventListener() {} },
  location: { hash: "" },
  fetch: () => Promise.reject(new Error("offline")),
  setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8").replace(/^init\(\);$/m, ""), sandbox);  // do not start the page
const card = JSON.parse(fs.readFileSync(0, "utf8"));
const out = vm.runInContext("(card) => stockDetail(card).textContent", sandbox)(card);
process.stdout.write(JSON.stringify(out));
"""


def render_detail(card):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "-e", RENDER_HARNESS, str(WEB_DIR / "app.js")],
        input=json.dumps(card), capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return re.sub(r"\s+", " ", json.loads(result.stdout))


def card_with(currency, reported):
    numbers = {
        "currency": currency, "roic": 0.2, "wacc": 0.09, "spread": 0.11, "nopat_annualized": 1997.0,
        "invested_capital": 2071.0, "market_cap": 36268.0, "enterprise_value": 35672.0, "eps_annualized": 2.0,
        "pe_annualized": 16.1, "pb": 13.6, "required_vs_current_x": 1.3, "scenario_roic": {},
        "interest_debt": 381.0, "cash": 977.0, "incomplete": False,
        "estimated_fields": ["wacc", "spread", "required_nopat", "required_vs_current_x", "scenario_roic"]
        + ([] if reported else ["invested_capital", "enterprise_value", "roic"]),
    }
    estimates = {
        "interest_debt": 111.0, "cash": 222.0, "wacc": 0.09,
        "scenario_opm": {"trough": 0.3, "mid": 0.5, "peak": 0.6},
    }
    return {
        "mention": {"quote": "q"}, "status": "ready", "note": "", "numbers": numbers, "estimates": estimates,
        "judgment": None,
    }


def test_us_card_amounts_are_in_usd_yi():
    text = render_detail(card_with("USD", reported=True))
    assert "36,268 億美元" in text
    assert "2,071 億美元" in text


def test_us_card_shows_the_official_debt_and_cash_not_claudes_guess():
    text = render_detail(card_with("USD", reported=True))
    assert "官方有息負債（含租賃） 381 億美元" in text
    assert "官方現金 977 億美元" in text
    assert "111" not in text and "222" not in text  # Claude's own debt/cash are not the ones used
    assert "資金成本 WACC 9.0% 估" in text  # the ratios are still Claude's estimates


def test_both_ways_of_counting_roic_are_shown_side_by_side():
    card = card_with("TWD", reported=True)
    card["numbers"].update({"roic_run_rate": 0.637, "nopat_run_rate": 29300.0})
    text = render_detail(card)
    assert "ROIC（四季合計） 20.0%" in text
    assert "ROIC（最新單季年化） 63.7%" in text
    assert "稅後營業利益（四季合計） 1,997 億" in text
    assert "稅後營業利益（最新單季年化） 29,300 億" in text
    assert "最新單季" not in render_detail(card_with("TWD", reported=True))


def test_a_raised_peak_scenario_is_explained_on_the_card():
    card = card_with("TWD", reported=True)
    card["numbers"].update({"peak_margin_raised": True, "operating_margin": 0.58})
    assert "高點情境取目前營業利益率 58.0%（Claude 估計的高點低於現況）" in render_detail(card)
    assert "高點情境取目前營業利益率" not in render_detail(card_with("TWD", reported=True))


def test_taiwan_card_with_official_debt_says_leases_are_not_in_it():
    card = card_with("TWD", reported=True)
    text = render_detail(card)
    assert "官方有息負債（不含租賃） 381 億" in text
    assert "官方現金 977 億" in text
    assert "含租賃）" not in text.replace("不含租賃", "")


def test_taiwan_card_keeps_the_plain_yi_unit_and_claudes_debt_and_cash():
    text = render_detail(card_with("TWD", reported=False))
    assert "36,268 億" in text and "美元" not in text
    assert "官方有息負債" not in text and "官方現金" not in text
    assert "111 億" in text and "222 億" in text
