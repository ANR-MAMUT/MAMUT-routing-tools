from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mamut_routing_tools.cli import app
from mamut_routing_tools.osm import fetch


@pytest.fixture()
def mock_osm_download(monkeypatch: pytest.MonkeyPatch, fixture_osm_path: Path) -> None:
    def download(_min_lat, _min_lon, _max_lat, _max_lon, path, **_options):
        path.write_bytes(fixture_osm_path.read_bytes())
        return {"path": str(path)}

    monkeypatch.setattr(fetch, "fetch_city_bbox", lambda city, country: (44.99, 3.99, 45.01, 4.01))
    monkeypatch.setattr(fetch, "fetch_and_store_bbox_osm", download)


@pytest.mark.parametrize("command", ["single", "preview"])
def test_fetch_city_and_generation_share_workspace(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_osm_download: None
) -> None:
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("MAMUT_TOOLS_WORKSPACE", str(workspace))
    runner = CliRunner()
    city = "Test  Ville"

    fetched = runner.invoke(app, ["osm", "fetch-city", city])
    assert fetched.exit_code == 0, fetched.output
    generated = runner.invoke(
        app, ["generate", command, city, "--method", "parametric_attach", "--n", "3", "--seed", "7"]
    )

    assert generated.exit_code == 0, generated.output
    assert (workspace / "osmdata" / "Test Ville.osm").is_file()
    assert not (tmp_path / "osmdata").exists()
    payload = json.loads(generated.stdout)
    if command == "single":
        assert Path(payload["folder"]).is_relative_to(workspace / "instances")
    else:
        assert payload["type"] == "FeatureCollection"


@pytest.mark.parametrize("override_osm_dir", [False, True])
def test_fetch_city_explicit_directory_precedence(
    override_osm_dir: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_osm_download: None,
) -> None:
    monkeypatch.chdir(tmp_path)
    env_workspace = tmp_path / "env-workspace"
    monkeypatch.setenv("MAMUT_TOOLS_WORKSPACE", str(env_workspace))
    workspace = tmp_path / "chosen workspace"
    args = ["osm", "fetch-city", "Testville", "--output-dir", str(workspace)]
    if override_osm_dir:
        args.extend(["--osm-dir", "site-data"])

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    expected_dir = tmp_path / "site-data" if override_osm_dir else workspace / "osmdata"
    assert (expected_dir / "Testville.osm").is_file()
    assert not env_workspace.exists()
    if override_osm_dir:
        assert not workspace.exists()


def test_generate_preview_rejects_invalid_city_with_default_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAMUT_TOOLS_WORKSPACE", str(tmp_path))

    result = CliRunner().invoke(app, ["generate", "preview", ".."])

    assert result.exit_code == 2 and "Invalid city name" in result.output
