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
