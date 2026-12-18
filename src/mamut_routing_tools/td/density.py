"""Population-density + land-cover rush-hour traffic, per road-graph edge.

The model is the ``urban-traffic`` engine shared with Woop / Melting Point
(the ``urban-traffic`` submodule; ``density`` extra). That engine answers
"how much slower than free flow is a leg leaving at 07:30" along a crow-fly
corridor; MAMUT already routes on real roads and materializes arrival-time
functions itself, so it takes only the engine's per-place term,
``engine.place_susceptibility``, read at each edge midpoint:

    speed_factor(edge, bin) = clip(1 - max_slowdown * susceptibility(edge) * peak(bin),
                                   min_speed_factor, 1)

Not used, deliberately: the crow-fly walk and its arrival-time fixed point (the
ATF materialization propagates time along the real path), the router baseline
divisor (bridge free-flow speeds are true per-class limits, not a router that
bakes in average congestion), and the engine's free-flow trip model (the bridge
supplies free flow).

PEAK. Each hourly bin gets the MEAN of the engine's diurnal profile over the bin
(its knots sit on half hours, so a one-minute trapezoid is exact). The bridge
day is a working day; the engine's weekend rule does not apply.

COVERAGE. The land-cover table is Corine (Europe). Elsewhere the engine reads
population only, with no warning: ``land_cover_coverage`` (in each overlay's
``params``) is the share of the road graph's edge length the engine read
through its land-cover band, so 1.0 is the full model and 0.0 a city outside
Corine (population-only, degraded).

INTENSITIES. Only ``moderate`` is calibrated: it is the engine's
``max_slowdown``. ``light`` and ``heavy`` scale it by 0.6 and 1.5 so the model
fits the bridge's three-intensity contract; they are not measured.

REPRODUCIBILITY. Three things pin the numbers a published overlay carries:

- the engine minor (``ENGINE_MINOR``): the engine bumps its minor on any
  change that moves an output;
- the reference tables, sha256-pinned in :data:`DENSITY_TABLES`, resolved from
  ``$MAMUT_TRAFFIC_H3_DIR`` or ``<workspace>/reference/traffic-h3/`` (downloaded
  there on first use from their Zenodo record, :data:`DENSITY_TABLES_DOI`);
- the engine's effective calibration, which its environment variables can
  override: :func:`model_snapshot` must hash to :data:`MODEL_SNAPSHOT_SHA256`,
  so an override is refused rather than silently baked into a benchmark.

Each overlay records all three in its ``params``, with ``land_cover_coverage``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mamut_routing_tools.workspace import resolve_workspace

if TYPE_CHECKING:
    from mamut_routing_tools.td.traffic import BridgeEdge

DENSITY_MODEL = "density"
ENGINE_MINOR = "0.1"
DENSITY_INTENSITY_SCALE: dict[str, float] = {"light": 0.6, "moderate": 1.0, "heavy": 1.5}

# sha256 of the canonical JSON of model_snapshot() for the engine's published
# defaults. Changes only with ENGINE_MINOR.
MODEL_SNAPSHOT_SHA256 = "384925831de4bdbf40e0cdd21fde51a314332c3ee4ac8839f919942de25fa736"

# --- reference tables -------------------------------------------------------
DENSITY_TABLES_ENV = "MAMUT_TRAFFIC_H3_DIR"
# Version DOI of the Zenodo record holding both tables: a published record's
# files never change, a rebuild is a new version with a new DOI.
DENSITY_TABLES_DOI = "10.5281/zenodo.24561890"
_ZENODO_FILES = "https://zenodo.org/records/24561890/files"


@dataclass(frozen=True)
class ReferenceTable:
    """One pinned reference parquet: its file name, content hash and source."""

    filename: str
    sha256: str
    size_bytes: int
    attribution: str
    license: str
    url: str | None = None  # download URL; None means local copies only


DENSITY_TABLES: dict[str, ReferenceTable] = {
    "population": ReferenceTable(
        filename="population_h3.parquet",
        sha256="cf76bda2a48454756369a7f1377e7065470d474a4a6174f9b908441222b73f5b",
        size_bytes=64_470_056,
        attribution="Kontur Population 2023-11-01",
        license="CC-BY-4.0",
        url=f"{_ZENODO_FILES}/population_h3.parquet?download=1",
    ),
    "land_cover": ReferenceTable(
        filename="land_cover_h3.parquet",
        sha256="e82aa03e361595301a739776dcf73b6ea594a1015b70b1d2f62922486247c1f8",
        size_bytes=3_276_524,
        attribution="Copernicus Corine Land Cover 2018 (100 m)",
        license="CC-BY-4.0",
        url=f"{_ZENODO_FILES}/land_cover_h3.parquet?download=1",
    ),
}


class DensityTablesError(RuntimeError):
    """The engine, a reference table or the calibration is not the pinned one."""


# ---------------------------------------------------------------------------
# table resolution
# ---------------------------------------------------------------------------


def density_tables_dir() -> Path:
    """Directory the reference tables are read from (not created)."""
    override = os.environ.get(DENSITY_TABLES_ENV)
    if override:
        return Path(override).expanduser()
    return resolve_workspace(create=False) / "reference" / "traffic-h3"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(table: ReferenceTable, target: Path) -> None:
    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        try:
            with httpx.stream("GET", table.url, follow_redirects=True, timeout=120.0) as response:
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 20):
                        handle.write(chunk)
        except httpx.HTTPError as error:
            raise DensityTablesError(
                f"{table.filename} is not in {target.parent} and could not be downloaded from "
                f"{table.url} ({error}). Set ${DENSITY_TABLES_ENV} to a directory holding "
                f"{', '.join(t.filename for t in DENSITY_TABLES.values())} (Zenodo record "
                f"{DENSITY_TABLES_DOI})."
            ) from error
        actual = _sha256_file(tmp)
        if actual != table.sha256:
            raise DensityTablesError(
                f"downloaded {table.filename} has sha256 {actual}, expected {table.sha256}"
            )
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def resolve_density_table(key: str) -> Path:
    """Local path of pinned table ``key``, downloading it when possible.

    Raises :class:`DensityTablesError` when the file is absent and cannot be
    fetched, or present with another sha256.
    """
    table = DENSITY_TABLES[key]
    path = density_tables_dir() / table.filename
    if not path.is_file():
        if table.url is None:
            raise DensityTablesError(
                f"{table.filename} not found in {path.parent}. The density traffic model needs the "
                f"pinned reference tables: set ${DENSITY_TABLES_ENV} to a directory holding "
                f"{', '.join(t.filename for t in DENSITY_TABLES.values())}, or rebuild them with the "
                "urban-traffic scripts."
            )
        _download(table, path)
    actual = _sha256_file(path)
    if actual != table.sha256:
        raise DensityTablesError(
            f"{path} has sha256 {actual}, expected {table.sha256}: a different table is a different "
            "traffic model (anchors and calibration travel with the bytes)"
        )
    return path


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------


def _engine():
    import urban_traffic
    from urban_traffic import engine

    version = urban_traffic.__version__
    if ".".join(version.split(".")[:2]) != ENGINE_MINOR:
        raise DensityTablesError(
            f"urban-traffic {version} installed, the density model is pinned to {ENGINE_MINOR}.x"
        )
    return engine


def model_snapshot() -> dict:
    """The engine's effective calibration, as the density model reads it.

    Everything here is env-overridable in the engine; the snapshot is what makes
    an override visible (and refused) instead of silently moving a benchmark.
    """
    from urban_traffic import land_cover

    engine = _engine()
    params = engine.DEFAULT_PARAMS
    return {
        "diurnal_profile": [list(knot) for knot in params.diurnal_profile],
        "max_slowdown": params.max_slowdown,
        "min_speed_factor": params.min_speed_factor,
        "density_exponent": params.density_exponent,
        "clc_weight": params.clc_weight,
        "land_cover_activity": dict(land_cover.ACTIVITY_WEIGHTS),
        "land_cover_friction": dict(land_cover.FRICTION_WEIGHTS),
        "activity_ring_k": land_cover.ACTIVITY_RING_K,
        "fine_resolution": engine.FINE_RESOLUTION,
    }


def _snapshot_sha256(snapshot: dict) -> str:
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def check_model_snapshot() -> dict:
    """The snapshot, or :class:`DensityTablesError` if it is not the pinned one."""
    snapshot = model_snapshot()
    actual = _snapshot_sha256(snapshot)
    if actual != MODEL_SNAPSHOT_SHA256:
        raise DensityTablesError(
            f"the urban-traffic calibration in this process (sha256 {actual}) is not the pinned one "
            f"({MODEL_SNAPSHOT_SHA256}); unset the engine's POPULATION_* / LAND_COVER_* environment "
            f"overrides. Effective values: {json.dumps(snapshot, sort_keys=True)}"
        )
    return snapshot


@functools.lru_cache(maxsize=2)
def _load_store(population_path: str, land_cover_path: str):
    return _engine().load_store(population_path, land_cover_path)


def load_density_store():
    """The engine store on the pinned tables (verified; cached per process)."""
    check_model_snapshot()
    return _load_store(str(resolve_density_table("population")), str(resolve_density_table("land_cover")))


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def density_peak_by_bin(num_bins: int = 24) -> list[float]:
    """Mean of the engine's diurnal profile over each of ``num_bins`` equal bins of the day."""
    profile = _engine().DEFAULT_PARAMS.diurnal_profile
    hours = np.array([knot[0] for knot in profile])
    values = np.array([knot[1] for knot in profile])
    width = 24.0 / num_bins
    peaks = []
    for b in range(num_bins):
        t = np.linspace(b * width, (b + 1) * width, 61)
        y = np.interp(t, hours, values, period=24.0)
        peaks.append(float(np.sum((y[1:] + y[:-1]) / 2.0) / (len(t) - 1)))
    return peaks


def _edge_midpoints(
    edges: list[BridgeEdge], vertex_ll: list[tuple[float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    lat = np.array([(vertex_ll[e.u][0] + vertex_ll[e.v][0]) / 2.0 for e in edges])
    lon = np.array([(vertex_ll[e.u][1] + vertex_ll[e.v][1]) / 2.0 for e in edges])
    return lat, lon


def density_land_cover_coverage(
    edges: list[BridgeEdge],
    vertex_ll: list[tuple[float, float]],
    store=None,
) -> float:
    """Share of the edges' length the engine reads through its land-cover band.

    ``place_susceptibility`` reads an edge midpoint in the engine's fine res-8
    table when that cell is a child of a res-7 cell carrying Corine land cover,
    and in the population-only res-7 table otherwise; this is the length-weighted
    share of the first case, rounded to 6 decimals. 1.0: the full model
    everywhere; 0.0: population only (a city outside Corine's European coverage).
    """
    engine = _engine()
    if store is None:
        store = load_density_store()
    fine = store.tables.get(engine.FINE_RESOLUTION) if engine.DEFAULT_PARAMS.clc_weight else None
    if not edges or fine is None:
        return 0.0
    lat, lon = _edge_midpoints(edges, vertex_ll)
    cells = np.asarray(engine.coordinates_to_cells(lat, lon, engine.FINE_RESOLUTION), dtype=np.uint64)
    _, covered = fine.locate(cells)
    length = np.array([e.length_m for e in edges], dtype=np.float64)
    total = float(length.sum())
    share = float(covered.mean()) if total <= 0.0 else float(length[covered].sum()) / total
    return round(share, 6)


def density_speeds(
    edges: list[BridgeEdge],
    vertex_ll: list[tuple[float, float]],
    intensity: str,
    store=None,
) -> list[list[float]]:
    """Per-edge 24-bin density-model speed profiles (m/s), aligned with ``edges``."""
    from mamut_routing_tools.td.traffic import (
        TD_MIN_SPEED_FACTOR,
        TD_NUM_BINS,
        td_free_speed_ms,
        td_round_speed,
    )

    engine = _engine()
    if store is None:
        store = load_density_store()
    if not edges:
        return []
    mid_lat, mid_lon = _edge_midpoints(edges, vertex_ll)
    susceptibility = engine.place_susceptibility(store, mid_lat, mid_lon)
    params = engine.DEFAULT_PARAMS
    max_slowdown = params.max_slowdown * DENSITY_INTENSITY_SCALE[intensity]
    floor = max(params.min_speed_factor, TD_MIN_SPEED_FACTOR)
    peaks = density_peak_by_bin(TD_NUM_BINS)

    speeds: list[list[float]] = []
    for index, edge in enumerate(edges):
        free = td_free_speed_ms(edge.road_class)
        sus = float(susceptibility[index])
        profile = [
            td_round_speed(free * min(1.0, max(floor, 1.0 - max_slowdown * sus * peak)))
            for peak in peaks
        ]
        speeds.append(profile)
    return speeds


def density_model_params(intensity: str) -> dict:
    """Provenance record of a density-model speeds file."""
    import urban_traffic

    snapshot = check_model_snapshot()
    return {
        "engine": {"package": "urban-traffic", "version": urban_traffic.__version__},
        "calibration": snapshot,
        "calibration_sha256": _snapshot_sha256(snapshot),
        "intensity_scale": DENSITY_INTENSITY_SCALE[intensity],
        "max_slowdown": snapshot["max_slowdown"] * DENSITY_INTENSITY_SCALE[intensity],
        "tables": {
            key: {
                "file": table.filename,
                "sha256": table.sha256,
                "doi": DENSITY_TABLES_DOI,
                "source": table.attribution,
                "license": table.license,
            }
            for key, table in DENSITY_TABLES.items()
        },
    }
