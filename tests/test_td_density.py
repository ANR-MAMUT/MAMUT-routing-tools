"""Density traffic model: the urban-traffic engine on the TD bridge.

The engine's own numbers are tested in its repository (urban-traffic,
including against a short corridor and at real control points). These tests
cover what MAMUT adds: table pinning, the per-edge hourly profiles, the
three intensities, provenance, and the refusals that keep a published overlay
reproducible. The real tables are 67 MB; tiny ones in the same schema are
written around Testville (45.000 N, 4.000-4.008 E) and pinned in their place.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("urban_traffic")

from h3ronpy import cells_area_km2, change_resolution_list, grid_disk  # noqa: E402
from h3ronpy.vector import coordinates_to_cells  # noqa: E402
from urban_traffic import engine, land_cover  # noqa: E402

import urban_traffic  # noqa: E402
from mamut_routing_tools.roadgraph.build import clear_caches, load_road_graph  # noqa: E402
from mamut_routing_tools.td import build_bridge, export_bridge, load_bridge_graph, load_bridge_speeds  # noqa: E402
from mamut_routing_tools.td import density  # noqa: E402
from mamut_routing_tools.td.density import (  # noqa: E402
    DENSITY_TABLES,
    DENSITY_TABLES_ENV,
    DensityTablesError,
    ReferenceTable,
    check_model_snapshot,
    density_land_cover_coverage,
    density_peak_by_bin,
    density_speeds,
    load_density_store,
)
from mamut_routing_tools.td.traffic import (  # noqa: E402
    TD_ALL_MODELS,
    TD_MODELS,
    TD_NUM_BINS,
    TrafficModelError,
    bridge_seed,
    collect_edges,
    td_free_speed_ms,
    vertex_latlon,
)

FLOOR = 355.0
REFERENCE = 33564.0
CENTRE = (45.000, 4.004)  # inside Testville


def _write_tables(folder: Path, *, density_per_km2: float) -> dict[str, Path]:
    """Population (res 7) and continuous-fabric land cover (res 8) over Testville."""
    folder.mkdir(parents=True, exist_ok=True)
    centre7 = int(np.asarray(coordinates_to_cells(np.array([CENTRE[0]]), np.array([CENTRE[1]]), 7), dtype=np.uint64)[0])
    disk = pa.array(grid_disk(np.array([centre7], dtype=np.uint64), 3))
    cells7 = np.unique(np.asarray(disk.values, dtype=np.uint64))
    pop = pa.table(
        {
            "cell": pa.array(cells7, pa.uint64()),
            "population": pa.array(np.full(len(cells7), density_per_km2 * 5.16), pa.float32()),
            "density": pa.array(np.full(len(cells7), density_per_km2), pa.float32()),
        }
    ).replace_schema_metadata(
        {"locusgen_population": json.dumps({"resolution": 7, "floor_density": FLOOR, "reference_density": REFERENCE})}
    )
    pop_path = folder / "population_h3.parquet"
    pq.write_table(pop, pop_path)

    listed = pa.array(change_resolution_list(cells7, 8))
    cells8 = np.unique(np.asarray(listed.values, dtype=np.uint64))
    full = np.rint(np.asarray(cells_area_km2(cells8), dtype=np.float64) / 0.01).astype(np.int64)
    lc = pa.table(
        {
            "cell": pa.array(cells8, pa.uint64()),
            **{
                f"px_{b}": pa.array(full if b == "continuous" else np.zeros(len(cells8), dtype=np.int64), pa.int32())
                for b in land_cover.BUCKET_NAMES
            },
        }
    ).replace_schema_metadata(
        {
            "locusgen_land_cover": json.dumps(
                {"resolution": 8, "buckets": {b: [i] for i, b in enumerate(land_cover.BUCKET_NAMES)}, "pixel_area_km2": 0.01}
            )
        }
    )
    lc_path = folder / "land_cover_h3.parquet"
    pq.write_table(lc, lc_path)
    return {"population": pop_path, "land_cover": lc_path}


@pytest.fixture
def synthetic_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Factory: write tables, pin their sha256 and point the model at them."""

    def make(*, density_per_km2: float = REFERENCE) -> dict[str, Path]:
        paths = _write_tables(tmp_path / "traffic-h3", density_per_km2=density_per_km2)
        for key, path in paths.items():
            pinned = DENSITY_TABLES[key]
            monkeypatch.setitem(
                DENSITY_TABLES,
                key,
                replace(pinned, sha256=density._sha256_file(path), size_bytes=path.stat().st_size),
            )
        monkeypatch.setenv(DENSITY_TABLES_ENV, str(paths["population"].parent))
        density._load_store.cache_clear()
        return paths

    yield make
    density._load_store.cache_clear()


def _graph_inputs(fixture_osm_path: Path):
    clear_caches()
    graph = load_road_graph(fixture_osm_path, only_intersections=True, trim_to_connected=True)
    return collect_edges(graph), vertex_latlon(graph)


def test_density_is_opt_in() -> None:
    # The default set (families, --all derivations) is unchanged, and the
    # default models keep their seeds.
    assert TD_MODELS == ("bpr", "wave")
    assert TD_ALL_MODELS == ("bpr", "wave", "density")
    assert bridge_seed(42, "bpr", "moderate") == 42 + 101 * 1 + 10007 * 2
    assert bridge_seed(42, "wave", "moderate") == 42 + 101 * 2 + 10007 * 2
    assert bridge_seed(42, "density", "moderate") == 42 + 101 * 3 + 10007 * 2


def test_installed_engine_is_the_pinned_calibration() -> None:
    # Fails when the engine's defaults move (a new minor) or an env override
    # is active in the test process.
    check_model_snapshot()


def test_peak_by_bin_is_the_bin_mean() -> None:
    peaks = density_peak_by_bin(TD_NUM_BINS)
    assert len(peaks) == TD_NUM_BINS
    assert all(0.0 <= p <= 1.0 for p in peaks)
    # 23:00-05:00 is the zero window.
    assert peaks[0] == peaks[3] == peaks[4] == peaks[23] == 0.0
    # 08:00-09:00: knots 0.942 / 0.960 / 0.929 on the half hours, so the
    # trapezoid mean is exact.
    assert peaks[8] == pytest.approx((0.942 + 0.960) / 4 + (0.960 + 0.929) / 4, abs=1e-12)


def test_profiles_follow_the_engine(synthetic_tables, fixture_osm_path: Path) -> None:
    synthetic_tables(density_per_km2=REFERENCE)
    edges, vertex_ll = _graph_inputs(fixture_osm_path)
    store = load_density_store()
    light = density_speeds(edges, vertex_ll, "light", store)
    moderate = density_speeds(edges, vertex_ll, "moderate", store)
    heavy = density_speeds(edges, vertex_ll, "heavy", store)
    peaks = density_peak_by_bin(TD_NUM_BINS)

    lat = np.array([(vertex_ll[e.u][0] + vertex_ll[e.v][0]) / 2 for e in edges])
    lon = np.array([(vertex_ll[e.u][1] + vertex_ll[e.v][1]) / 2 for e in edges])
    susceptibility = engine.place_susceptibility(store, lat, lon)
    assert (susceptibility == 1.0).all()  # reference density, continuous fabric

    assert len(moderate) == len(edges)
    for edge, lo, mid, hi in zip(edges, light, moderate, heavy):
        free = td_free_speed_ms(edge.road_class)
        assert len(mid) == TD_NUM_BINS
        assert all(0 < v <= free + 1e-3 for v in mid)
        # Zero window: free flow. Evening peak: susceptibility 1 x 0.42.
        assert mid[3] == pytest.approx(free, abs=1e-3)
        assert mid[17] == pytest.approx(free * (1 - 0.42 * peaks[17]), abs=1e-3)
        assert all(a >= b >= c for a, b, c in zip(lo, mid, hi))
    assert density_speeds(edges, vertex_ll, "moderate", store) == moderate


def test_build_bridge_density_round_trips(synthetic_tables, fixture_osm_path: Path, tmp_path: Path) -> None:
    synthetic_tables(density_per_km2=REFERENCE)
    clear_caches()
    built = build_bridge(osm_path=fixture_osm_path, city_slug="Testville", models=["density"], intensities=["moderate"])
    out_dir = export_bridge(
        osm_path=fixture_osm_path,
        city_slug="Testville",
        out_root=tmp_path / "td-bridge",
        models=["density"],
        intensities=["moderate"],
    )
    disk_graph = load_bridge_graph(out_dir / "graph.json")
    disk = load_bridge_speeds(out_dir / "speeds-density-moderate.json", disk_graph)
    record = built.speeds[("density", "moderate")]
    assert record == disk
    assert record.num_trips == 0
    assert record.params["max_slowdown"] == pytest.approx(0.42)
    assert record.params["engine"]["version"] == urban_traffic.__version__
    assert record.params["calibration_sha256"] == density.MODEL_SNAPSHOT_SHA256
    assert record.params["tables"]["population"]["sha256"] == DENSITY_TABLES["population"].sha256
    assert record.params["land_cover_coverage"] == 1.0


def test_land_cover_coverage_tells_a_city_outside_corine(synthetic_tables, fixture_osm_path: Path) -> None:
    # Testville sits inside the synthetic land-cover footprint: the full model.
    synthetic_tables(density_per_km2=REFERENCE)
    edges, vertex_ll = _graph_inputs(fixture_osm_path)
    store = load_density_store()
    assert density_land_cover_coverage(edges, vertex_ll, store) == 1.0
    # The same graph moved 20 degrees north has no land cover under it (as a
    # city outside Corine): population only, and the overlay says so.
    moved = [(lat + 20.0, lon) for lat, lon in vertex_ll]
    assert density_land_cover_coverage(edges, moved, store) == 0.0
    assert density_land_cover_coverage([], vertex_ll, store) == 0.0


def test_tables_download_from_their_zenodo_record() -> None:
    record = density.DENSITY_TABLES_DOI.rsplit(".", 1)[1]
    for table in DENSITY_TABLES.values():
        assert table.url == f"https://zenodo.org/records/{record}/files/{table.filename}?download=1"


def test_missing_tables_raise_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixture_osm_path: Path) -> None:
    monkeypatch.setenv(DENSITY_TABLES_ENV, str(tmp_path / "empty"))
    for key, table in list(DENSITY_TABLES.items()):  # local copies only: no network in tests
        monkeypatch.setitem(DENSITY_TABLES, key, replace(table, url=None))
    density._load_store.cache_clear()
    with pytest.raises(DensityTablesError, match=DENSITY_TABLES_ENV):
        load_density_store()
    clear_caches()
    with pytest.raises(TrafficModelError, match="density traffic model unavailable"):
        build_bridge(osm_path=fixture_osm_path, city_slug="Testville", models=["density"], intensities=["moderate"])


def test_failed_download_raises_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # What an unpublished (or unreachable) Zenodo record answers.
    import contextlib

    import httpx

    @contextlib.contextmanager
    def not_found(method, url, **kwargs):
        yield httpx.Response(404, request=httpx.Request(method, url))

    monkeypatch.setenv(DENSITY_TABLES_ENV, str(tmp_path / "empty"))
    monkeypatch.setattr(httpx, "stream", not_found)
    with pytest.raises(DensityTablesError, match=DENSITY_TABLES_ENV) as raised:
        density.resolve_density_table("land_cover")
    assert density.DENSITY_TABLES_DOI in str(raised.value)
    assert list((tmp_path / "empty").iterdir()) == []  # no partial file left behind


def test_table_with_another_sha256_is_refused(synthetic_tables, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = synthetic_tables()
    monkeypatch.setitem(DENSITY_TABLES, "population", replace(DENSITY_TABLES["population"], sha256="0" * 64))
    with pytest.raises(DensityTablesError, match="sha256"):
        density.resolve_density_table("population")
    assert paths["population"].is_file()


def test_calibration_override_is_refused(synthetic_tables, monkeypatch: pytest.MonkeyPatch) -> None:
    # What POPULATION_MAX_SLOWDOWN=0.5 in the environment would do to the engine.
    synthetic_tables()
    monkeypatch.setattr(engine, "DEFAULT_PARAMS", replace(engine.DEFAULT_PARAMS, max_slowdown=0.5))
    with pytest.raises(DensityTablesError, match="calibration"):
        load_density_store()


def test_other_engine_minor_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urban_traffic, "__version__", "0.2.0")
    with pytest.raises(DensityTablesError, match="pinned to"):
        density_peak_by_bin()
