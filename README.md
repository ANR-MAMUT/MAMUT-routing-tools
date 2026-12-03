# MAMUT-routing-tools

[![PyPI](https://img.shields.io/pypi/v/mamut-routing-tools)](https://pypi.org/project/mamut-routing-tools/)

Local generation tool suite for the [MAMUT-routing](https://github.com/ANR-MAMUT/MAMUT-routing) benchmark project: OSM city acquisition, a road-graph engine, BKS route-geometry materialization, and interactive CVRP / VRPTW / time-dependent (TDVRP, TDVRPTW) instance generation. The public MAMUT-routing website is fully static; everything compute-heavy lives here and runs on your own machine.

Part of the [ANR MAMUT project](https://anr.fr/Projet-ANR-22-CE22-0016).

## Status

Beta. All benchmark generation now lives here: the website's former Julia backend has been fully ported to Python and removed. Interfaces may still change between releases.

## Components

- `mamut-tools roadgraph`: build and inspect drivable road graphs from OSM XML extracts. The construction is a faithful Python port of the OpenStreetMapX.jl pipeline the project previously used (same road classes, oneway rules, intersection segmentation, ENU distances, and strongly-connected trim), so graphs and route geometry stay consistent with previously published data.
- `mamut-tools geometry`: materialize road-following polylines for Best-Known Solutions (BKS), in the exact artifact format the MAMUT-routing website consumes.
- `mamut-tools osm fetch-city`: download and structurally validate a purpose-filtered OSM extract for a city by name, using atomic tiled road and POI acquisition plus a persistent tile cache when a single Overpass query would be too large.
- `mamut-tools generate`: per-instance generation on city road graphs — `single` (CVRP), `preview`, `derive-vrptw` (the fastest-metric VRPTW twin), and `derive-td` (the TDVRP + TDVRPTW twins: traffic overlay → arrival-time functions → time-window lift to time-dependent feasibility). Batch family generation (many cities × sizes) is delegated to per-campaign scripts that call the `mamut_routing_tools.family` and `mamut_routing_tools.td` library.
- `mamut-tools solve` runs a solver from the library registry, with PyVRP as the default. The solver configuration can also select FILO2, HGS-CVRP, AILS-II, LKH-3 or a user-provided CVRPLIB executable. Use `mamut-routing solvers list` to inspect the available solvers. The family checker evaluates the routes under `binary64-exact-v1` for static instances or `td-binary64-exact-v1` for TD instances. The command prints a solution file for `mamut-routing check` and `bks submit`. Its flags match `mamut-routing solve`, including `--time-limit-s` and `--save-bks --authors NAME`. The older `--time-limit` and `--update-bks` flags still work. Kayros 1.7.1 targets the historical TD contract and requires a separate environment with mamut-routing-lib below 0.12.
- `mamut-tools bks-campaign`: BKS campaigns from a TOML spec -- `plan` (dry run), `baseline` (freeze the stored BKS), `run` (resumable, memory-aware, one worker process per run, so a worker killed for memory loses only its run; every run checked and archived, none written as a BKS; `warm_start = "best"` runs start last, from the best result the campaign has by then), `harvest` (the single writer: each instance's best run, unless clearly worse than the baseline, through the BKS store, which compares exact costs; every harvest is kept under `harvests/`, an interrupted or partly failed one included), `report` (`ledger.csv`, `cross-solver.csv`). The first Ctrl-C lets the running runs finish and a second aborts them; SIGTERM (`kill`, `timeout`, a scheduler) aborts at once, and the next `run` redoes the stopped runs. See `mamut_routing_tools.bks_campaign.spec` for the spec format.
- `mamut-tools convert`: converters for external benchmark distributions (`blauth2024`). The inverse direction, exporting any `.vrp.json` to the classic CVRPLIB `.vrp` (or Solomon `.txt`) for solvers that do not read the lib contract, lives in mamut-routing-lib as `mamut-routing export vrp`; the workbench GUI exposes it as "Download .vrp".
- `mamut-tools gui`: a CLI-owned local workbench GUI (loopback server with token security) for fetching cities, previewing, generating, solving, and rendering road-following routes on a map. Long operations run as persistent jobs with real state/logs; solver runs are checker-validated, retained across restarts, and comparable by objective, fleet, loads, route edges, and customer grouping. The Solve tab's Solver select lists every registered solver, disabled with the reason when it is not installed or cannot take the selected variant (coordinate solvers on road metrics, static solvers on TD instances).

The solve command and campaign run files (schema version 2) preserve the solver's objective in the optional `solver_report`. When that report identifies a routing cost in known units, `solver_cost` displays it in family units, rounded once to binary64. For example, a vehicle-first PyVRP run records its penalized objective and the distance component from which the display is computed. The family checker independently prices the routes for BKS comparison. Campaign harvest also accepts schema 1 runs and reprices their routes. Their older numerical fields stay in the original archive.

### Regenerating, deriving and saved runs (0.6.0)

- **No silent overwrite.** An instance name encodes city, method, size and the minimum fleet `k`, so another seed,
  demand type or depot often gives the same name. `generate single` (and the GUI, and bulk generation) compare the
  new instance with the one on disk by content: identical content is left untouched (`"action": "unchanged"`),
  different content is written as `<name>-2`, `-3`... (`renamed`), or with `--replace` (the GUI's "Replace
  existing") replaces it after deleting everything derived from it: VRPTW and TD twins, BKS (`replaced`).
- **Saved runs follow their instance.** A solver or imported run records the sha256 of the instance file it was
  validated on; after a replace the run is listed as stale, no longer counted, and refused by compare and render.
- **Feasible anchors.** `derive-vrptw` centres `route_centered` windows on capacity-and-horizon-feasible routes and
  stores them (`anchor_routes`); `derive-td` certifies the windows along them (splitting a route that no longer
  returns by the horizon under traffic), so n = 200 and beyond derive. Failures raise `TDDerivationError`
  (`derive-td` exits 1) and nothing is written: the twins and sidecars are staged and verified first. The twins
  record the sha256 of their inputs; a re-run after the base changed re-derives them instead of keeping them.
- **Family builds are all or nothing.** `family.build_td` stages the VRPTW file, overlays and twins, verifies them,
  then publishes; an existing `atf_sha256` is reused only when it pins exactly the same road graph and overlay.

The traffic models (`bpr` commuter simulation, `wave` rush-hour dip) and the road-graph time-dependent travel model live in `mamut_routing_tools.td`; the family build engine (base publish, VRPTW derivation, TD-twin materialization) lives in `mamut_routing_tools.family`.

## Install

Requires Python 3.11 or later. PyPI tools 0.6.0 provide their published command-line interface. For edition `r1` generation, materialization and solver commands documented in this checkout, install the source revision pinned by the collection.

### Option A — from PyPI (recommended for users)

Published on [PyPI](https://pypi.org/project/mamut-routing-tools/). With [uv](https://github.com/astral-sh/uv), no installation step is needed:

```bash
uvx --from mamut-routing-tools mamut-tools --help
```

Or install it into an environment:

```bash
pip install mamut-routing-tools
# or
uv add mamut-routing-tools
```

### Option B — from source (recommended for contributors)

Clone the repository and use the project environment:

```bash
git -c url.https://github.com/.insteadOf=git@github.com: clone --recurse-submodules https://github.com/ANR-MAMUT/MAMUT-routing-tools.git
cd MAMUT-routing-tools
uv sync --locked
uv run mamut-tools --help
uv run pytest
```

The two variants differ in where the `MAMUT-routing-lib` contract library comes from. A PyPI install resolves it from PyPI. A source checkout builds it from the vendored submodule, at the exact commit this repository pins, because the tools regularly use library features that are not released yet. That is why the clone must be recursive, and why the submodule has to be up to date before `uv sync`.

### Optional Kayros solver

The `kayros` extra requires Kayros 2.0.0.dev0 or later for the current TD checker. The source checkout pins the Kayros revision in `uv.lock`. The development build supports CPython 3.11 to 3.14 on Linux x86-64 and requires a C++23 compiler, Boost.Graph and the GMP development files. From a recursive checkout, build the pinned MAMUT library for the same interpreter so Kayros can find it in its isolated build environment:

```bash
wheelhouse=$(mktemp -d)
uv build --python 3.12 --wheel --out-dir "$wheelhouse" MAMUT-routing-lib
UV_FIND_LINKS="$wheelhouse" uv sync --locked --python 3.12 --extra kayros
.venv/bin/mamut-tools solve path/to/instance.vrp.json --solver kayros
```

To install Kayros 2.0 from a development wheel, put the matching CPython wheel in the directory assigned to `wheelhouse` above. The command below installs the tools from this checkout, library 0.13.0 and the compatible Kayros development wheel. [Kayros wheel build](https://github.com/0nyr/kayros/actions/runs/45757149169)

```bash
uv build --wheel --out-dir "$wheelhouse" .
python -m pip install --find-links "$wheelhouse" 'mamut-routing-lib==0.13.0' 'mamut-routing-tools[kayros]==0.7.0.dev0'
python -m pip check
```

A base tools checkout can generate instances, materialize sidecars and verify routes without Kayros. The compatible Kayros 2.0 release has its own publication schedule. For an experiment using Kayros 1.7.1, install its historical library dependency in a separate environment.

## Rebuild a published distance matrix

From the root of a collection checkout with the Mamut2026 family initialized, pass a descriptor or a directory to the installed tools. This example uses the 156-customer Amiens instance.

```bash
mamut-tools generate materialize-distances benchmarks/Mamut2026/CVRP/fastest/amiens/n=156
```

A missing matrix is rebuilt from the published road sidecar. The command checks the result against the descriptor's SHA-256 before writing it (`written`). An existing matrix yields `kept`. To verify the full set of inputs, use the library's `mamut-routing verify-manifest` on the descriptor.

## Onboarding: discovering the CLI

Everything in this suite is reachable from the single `mamut-tools` entry point, and **every level of the command tree answers `--help`**. You do not need to hunt through this README for a flag: ask the CLI directly.

```bash
uv run mamut-tools --help              # top level: lists all command groups
uv run mamut-tools gui --help          # a command group: lists its sub-commands
uv run mamut-tools gui start --help    # a sub-command: its options and defaults
```

To find out which build you are actually running, use `--version` (or `-V`):

```bash
uv run mamut-tools --version
# mamut-tools 0.6.0 (/path/to/MAMUT-routing-tools/src/mamut_routing_tools)
```

It prints the version alongside the package location, which tells you whether you are on a PyPI install or an editable source checkout.

The top level lists the command groups (`roadgraph`, `geometry`, `osm`, `generate`, `solve`, `gui`); drilling down one level at a time is the intended way to explore. When in doubt, add `--help` to whatever you just typed.

### Starting and stopping the workbench GUI

The GUI is the friendliest way to fetch a city, generate instances, solve them, and see routes drawn on a map. The CLI owns the server process: `start` launches it as a detached background process and returns immediately, so your shell stays free.

```bash
uv run mamut-tools gui start
```

This prints a URL carrying the access token for that server instance, and opens it in your browser:

```
Workbench GUI running (pid 391337), workspace /path/to/.cache/mamut-tools
http://127.0.0.1:39117/?token=<token>
```

The port is picked automatically and the server binds to loopback only, so it is never reachable from outside your machine. Useful options: `--port <N>` to pin a port, `--no-open` to skip opening the browser (handy over SSH), `--output-dir <DIR>` to choose the workspace directory holding generated instances, and `--benchmarks-dir <DIR>` to point at a folder of published collections (see "Checking a solution for a published instance").

Check on it or shut it down with:

```bash
uv run mamut-tools gui status   # running? healthy? which URL and workspace?
uv run mamut-tools gui stop     # terminate the background server
```

The map (MapLibre GL) offers the CARTO Positron and Dark Matter vector basemaps on top of OpenStreetMap tiles. CARTO basemaps need an API key, free within the CARTO fair-use tier (request one at https://carto.com/basemaps/apikey, and keep the CARTO and OpenStreetMap attribution visible, which the GUI does). Export it as `MAMUT_BASEMAP_API_KEY` before `mamut-tools gui start` (or `gui run`): the server inlines it into the page. Without it the map falls back to OpenStreetMap tiles only. Never commit the key.

With a run displayed, **Animate** (on the map beside **Clear map**; in the Displayed solution card when the window is narrow) plays its vehicles on the map with deck.gl, which is loaded on demand. The timeline endpoint `GET /api/instances/{id}/solutions/{run}/timeline` uses the free-flow `fastest` arc times. A vehicle with time windows leaves at depot opening. The timeline applies waiting, service and deadline checks to exact binary64 operands and rounds each event once for display. Capacity-only routes use an illustrative clock starting at zero. A run those times cannot clock (no `fastest` variant, a run solved on another metric that misses a window under them) plays at constant speed, and the bar says why. Inside an arc, a vehicle's position is interpolated by distance along the drawn road path.

The workbench Compare command reprices both sets of routes on the current instance under the family profile. It orders the exact costs, including the fleet priority for hierarchical objectives. The displayed cost difference and percentage gap each round once to binary64. A reference cost of zero has no percentage gap.

`gui status` reprints the tokened URL, which is the quickest way to recover it if you lose the browser tab. If you would rather watch the server logs live, `gui run` runs it in the foreground instead (development mode, stop with Ctrl-C).

Generated instances remain under `<workspace>/instances/`. Generation controls include the historical POI amenity selection and random, centered, or excentered depot placement. Hybrid sampling exposes its target POI/parametric proportion; parametric sampling exposes the customer distribution, number of clusters, and clustering radius/decay distance. The GUI keeps its additional durable state separately:

- validated solver runs under `<workspace>/solutions/<instance-id>/`;
- job records under `<workspace>/state/jobs/`;
- append-only job logs under `<workspace>/state/logs/`.

The selected instance's **Download** menu offers the zip of every artifact and "Download .vrp", which exports the metric variant chosen in that menu as one classic CVRPLIB `.vrp` file (explicit full matrix, the published costs; rendered by mamut-routing-lib's `mamut_routing_lib.cvrplib`, so it matches `mamut-routing export vrp` and the website download byte for byte). For the euclidean variant an `EUC_2D` checkbox writes a coordinates-only file instead, whose TSPLIB `nint` costs differ from the published ones.

### Checking a solution for a published instance

The Visualize tab has two sources. **Workspace** lists the instances generated here; **Benchmarks** lists the static instances (CVRP and VRPTW) of the published geographic collections found on disk, today Mamut2026 and Poryos2026. Pick a family and problem class, then an instance: the map shows its depot and customers, the published BKS of each metric variant is listed as a reference run, and **Check my solution** opens the import form (CVRPLIB `.sol`, JSON routes or an LKH-3 MTSP solution file). The reference checker decides: a rejected solution comes back with the checker's reason and nothing is stored; an accepted one is stored in your workspace, drawn on the instance's published road graph, and shown with its gap to the BKS. Comparing, animating and solving locally work as for a generated instance.

The benchmarks folder is read-only: runs are kept under `solutions/` in the workspace, never in the collection. The folder is found, in this order, from `--benchmarks-dir` (on `gui start` and `gui run`), `MAMUT_ROUTING_BENCHMARKS_ROOT`, `MAMUT_ROUTING_ROOT/benchmarks`, or a `benchmarks` folder with collections at or above the directory the GUI is started in (a MAMUT-routing checkout). Time-dependent instances and the classic families are not offered there yet. A published BKS is listed with the validation recorded in its file rather than checked again on every listing; comparing against it reprices both solutions exactly.

Both instances and solutions remain available after the GUI or machine restarts, until their workspace files are removed. Selecting an instance immediately displays its depot and customer positions without requiring a solve. The panel's Displayed solution card says what is drawn and switches it; the Runs tab lists every saved run by metric and objective, best first, with its gap to the best. Select any saved run to render it again—the customer markers then adopt their route colors—or press Compare on another run of the same group to inspect cost and route-count deltas, route loads, changed directed edges, and changes to customer grouping. Cancellation: queued work stops immediately; a running PyVRP solve stops at its next iteration and an external solver is killed with its process group (also when the server stops); a matrix calculation stops at its next safe checkpoint. Solutions found elsewhere can be imported from the Runs tab (CVRPLIB `.sol`, JSON routes or an LKH-3 MTSP solution file); they are checked before they are stored.

The GUI fetches every POI category shown in its category picker when acquiring a city. Category checkboxes filter generation only, so changing them later does not require another OSM download. The lower-level `mamut-tools osm fetch-city` command remains configurable through repeated `--poi-category` options.

### If the tool does not behave as documented

You are most likely running a different revision than you think. Start by asking the tool itself, then bring the checkout up to date:

```bash
uv run mamut-tools --version    # which version, and from which directory?
git pull --recurse-submodules   # update the repo AND the vendored submodule
uv sync                         # re-resolve dependencies afterwards
```

The `MAMUT-routing-lib` submodule is a frequent source of confusion: a conflict or a stale checkout there is easy to miss, and it leaves you on old behaviour with no obvious symptom. `git status` in the repository root reports a modified submodule; `git submodule update --init --recursive` puts it back on the pinned commit. Always run `uv sync` after pulling, since the dependency set moves between releases.

## Quick examples

```bash
# Fetch Tokyo's urban area into the workspace's osmdata directory. The
# administrative bbox includes distant islands, so clamp it around the city.
uv run mamut-tools osm fetch-city Tokyo --country Japan --max-radius-km 15

# Road-cache builds skip POIs and download only road classes used by the engine
uv run mamut-tools osm fetch-city Tokyo --country Japan --max-radius-km 15 --profile road_cache

# Generation defaults to the seven built-in POI categories; override them by
# repeating --poi-category
uv run mamut-tools osm fetch-city Lyon --profile generation \
  --poi-category restaurant --poi-category cafe

# When running inside MAMUT-routing-tools, target the parent site's data folder
uv run mamut-tools osm fetch-city Tokyo --country Japan --max-radius-km 15 --osm-dir ../osmdata

# Verify that an extract has bounds, nodes and ways and contains no error remark
uv run mamut-tools osm validate ../osmdata/Tokyo.osm

# Road-graph statistics for a city extract
uv run mamut-tools roadgraph info path/to/City.osm

# Materialize a route-geometry group plan (website build contract)
uv run mamut-tools geometry materialize-plan plan.json --repo-root path/to/MAMUT-routing --result-dir out/
```

### OSM download profiles

`osm fetch-city` saves extracts under `osmdata/` in the resolved workspace, where
`generate single` and `generate preview` look for them. Set `MAMUT_TOOLS_WORKSPACE`
or pass `--output-dir` to choose the workspace. Use `--osm-dir` to target an
extract directory directly.

- `generation` (default) downloads only the 16 road classes understood by the road engine, skeleton coordinates for their referenced nodes, and selected POI nodes. Roads and POIs use separate Overpass queries, so a POI failure cannot invalidate complete road data.
- `road_cache` downloads the filtered road network without POIs. This is the profile used by the MAMUT-routing site build.
- `full` retains the broad `highway=*` and `amenity=*` behavior for compatibility.

Successful tile responses are validated and cached under `<osm-dir>/.mamut-osm-tile-cache`. Repeating an interrupted request reuses those tiles; pass `--no-tile-cache` to disable reuse or `--tile-cache-dir` to choose another location.

## Academic citation

The authors, in citation order, are Adrien Pichon, Florian Rascoussier, Romain Billot, Lina Fahed, Alexandru-Liviu Olteanu, Marc Sevaux and Christine Solnon. The 2 lead authors are ordered alphabetically by surname, followed by the scientific supervisors in alphabetical order. Cite this project using [CITATION.cff](CITATION.cff), which includes all authors' ORCID identifiers.
