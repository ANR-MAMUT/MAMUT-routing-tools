"""Exercise delayed replies from the instance picker and saved solution switcher."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src/mamut_routing_tools/gui/static/workbench.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node is needed for the browser asset tests")


def run_browser_functions(names: list[str], body: str) -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    functions = []
    for name in names:
        function = re.search(rf"^(?:async )?function {name}\(.*?^\}}", source, re.MULTILINE | re.DOTALL)
        assert function, name
        functions.append(function.group())
    script = "\n".join(functions) + """
const assert = require("node:assert/strict");
function pending() {
  let resolve, reject;
  const response = new Promise((ok, fail) => { resolve = ok; reject = fail; });
  return { response, resolve, reject };
}
""" + body
    subprocess.run(["node", "-e", script], check=True, timeout=15)


def test_slow_benchmark_selection_cannot_replace_a_later_pick() -> None:
    run_browser_functions(["selectInstance", "selectBenchmark"], """
const state = { instances: [{instance_id: "workspace"}], benchmarkObjects: new Map(), instanceSelection: 0 };
const replies = new Map();
const api = path => { const next = pending(); replies.set(path.split("/").pop(), next); return next.response; };
const placeName = String;
let selected;
const activateInstance = instance => { selected = instance.instance_id; };
(async () => {
  const first = selectBenchmark("A");
  const next = selectBenchmark("B");
  replies.get("B").resolve({ instance: { instance_id: "B" } });
  await next;
  replies.get("A").resolve({ instance: { instance_id: "A" } });
  await first;
  assert.equal(selected, "B");
  const slow = selectBenchmark("C");
  selectInstance(0);
  replies.get("C").reject(new Error("obsolete request"));
  await slow;
  assert.equal(selected, "workspace");
})().catch(error => { console.error(error); process.exitCode = 1; });
""")


def test_slow_run_render_cannot_overwrite_the_displayed_solution() -> None:
    run_browser_functions(["displaySolutionRun"], """
const instance = { instance_id: "I" };
const state = { selected: instance, solutionSelection: 0 };
const runs = ["A", "B", "C"].map(run_id => ({run_id, metadata: {metric: "fastest"}}));
const allSolutionRecords = () => runs;
const loadInstanceMapData = async () => ({});
const replies = new Map();
const api = path => { const next = pending(); replies.set(path.split("/")[5], next); return next.response; };
const metricSelect = {value: "euclidean"};
const el = () => metricSelect;
const refreshedMetrics = [];
const syncVrpExportControls = () => {};
const loadSolvers = async () => { refreshedMetrics.push(metricSelect.value); };
const resetRouteViewDefaults = () => {};
const previewLayers = {clearLayers() {}};
const drawRoutes = () => {};
const refreshSolutionControls = () => {};
const renderSelected = () => {};
const status = () => {};
const displayInstanceOnly = () => { state.selectedRunId = null; state.lastRendered = null; };
const tick = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  const first = displaySolutionRun("A");
  await tick();
  const next = displaySolutionRun("B");
  await tick();
  const renderedB = {summary: {render_mode: "B"}};
  replies.get("B").resolve(renderedB);
  await next;
  replies.get("A").resolve({summary: {render_mode: "A"}});
  await first;
  assert.equal(state.selectedRunId, "B");
  assert.equal(instance.solved.run_id, "B");
  assert.deepEqual(refreshedMetrics, ["fastest"]);
  assert.equal(state.lastRendered, renderedB);
  const slow = displaySolutionRun("C");
  await tick();
  await displaySolutionRun(null);
  replies.get("C").reject(new Error("obsolete render"));
  await slow;
  assert.equal(state.selectedRunId, null);
  assert.equal(state.lastRendered, null);
})().catch(error => { console.error(error); process.exitCode = 1; });
""")
