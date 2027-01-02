"""Integration tests: the notebook's pipeline end to end, with real samplers, on real network data.

    network files -> graph -> centrality -> Q matrix -> BQM -> sampler -> JSON log -> feasibility boundary

These tests are slower than the unit tests and are marked "integration"; run them alone with
`pytest -m integration`, or skip them with `pytest -m "not integration"`.

The last test checks the JSON logs committed under logs/ against the current code, with the vertex costs
and network files the logged runs used (see logged_run_vertex_costs and logged_run_base_dir). The
Apulia, Fossolo and ZJ runs read logs/run_inputs, so the WDN_BASE_DIR environment variable, which reads
Data/ from another folder, affects only the Modena runs. A run is skipped only if its own Data/WDN_Data
folder is missing.
"""

from __future__ import annotations

import io
import itertools
import json
import os
from contextlib import redirect_stdout
from pathlib import Path

import neal
import numpy as np
import pytest
from enumeration_solver import placement_cost
from tabu import TabuSampler

from src import formulations, network, plotting, results_io

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).parents[2]
# Folder that contains Data/WDN_Data for the logs regression test: WDN_BASE_DIR if set, else the repository root.
DATA_BASE_DIR = Path(os.environ.get("WDN_BASE_DIR", REPO_ROOT))
# Network files that the logged runs read and that were corrected since (see logs/run_inputs/README.md).
RUN_INPUTS_DIR = REPO_ROOT / "logs" / "run_inputs"
# The largest relative difference between a logged energy and the rebuilt model over the 19,367 logged
# samples is 6e-8 (Modena, simulated annealing).
LOGGED_ENERGY_RTOL: float = 1e-7
SENSORS: int = 5  # C(18, 5) = 8,568 placements: small enough to enumerate exactly
SEED: int = 7


@pytest.fixture
def test_network(test_network_base_dir):
    """The 18-node Test network as the notebook builds it (cells 3 to 7), with the notebook's rho."""
    with redirect_stdout(io.StringIO()):  # WDN_network_data prints every file path it reads
        coords, edges, water_consumption = network.WDN_network_data("Test", base_dir=test_network_base_dir)
    graph = network.Construct_Graph("Test", coords, edges)
    vertex_cost, edge_weight = network.centrality(graph, water_consumption)
    rho = float(np.sum(np.abs(list(vertex_cost.values()))) + 1)
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, SENSORS, rho)
    return {
        "graph": graph,
        "vertex_cost": vertex_cost,
        "edge_weight": edge_weight,
        "rho": rho,
        "bqm": formulations.QUBO_dimod(Q, beta=cQ),
    }


@pytest.fixture
def exact_optimum(test_network) -> float:
    """The best objective with exactly SENSORS sensors, by enumerating every such placement."""
    nodes = list(test_network["graph"].nodes())
    best = float("inf")
    for chosen in itertools.combinations(nodes, SENSORS):
        sensors = {node: int(node in chosen) for node in nodes}
        best = min(best, placement_cost(test_network["vertex_cost"], test_network["edge_weight"], sensors))
    return best


@pytest.mark.parametrize(
    "run_sampler",
    [
        lambda bqm: neal.SimulatedAnnealingSampler().sample(bqm, num_reads=200, seed=SEED),
        lambda bqm: TabuSampler().sample(bqm, num_reads=10, timeout=20, seed=SEED),
    ],
    ids=["simulated_annealing", "tabu_search"],
)
def test__pipeline__given_the_test_network__sampler_returns_a_feasible_placement_no_better_than_the_optimum(
    test_network, exact_optimum, run_sampler
) -> None:
    # A heuristic may miss the optimum, but its best sample must use exactly s sensors (the penalty is
    # large enough) and can never beat the true optimum (if it did, the energy would be wrong).

    # Act
    best = run_sampler(test_network["bqm"]).first

    # Assert
    assert sum(best.sample.values()) == SENSORS
    assert best.energy >= exact_optimum - 1e-9


def test__pipeline__given_a_sampler_run_saved_to_json__reloads_it_and_finds_the_feasibility_boundary(
    test_network, tmp_path
) -> None:
    # Arrange
    sampleset = neal.SimulatedAnnealingSampler().sample(test_network["bqm"], num_reads=200, seed=SEED)
    qubo_parameters = {"rho": test_network["rho"], "s": SENSORS, "num_variables": 18}

    # Act
    results_io.save_results_json(
        {"results": {"min_energy": sampleset.first.energy}},
        "Test",
        "SimulatedAnnealing",
        str(tmp_path),
        sample_data=results_io.extract_sample_data(sampleset.aggregate()),
        qubo_parameters=qubo_parameters,
    )
    with redirect_stdout(io.StringIO()):
        result = plotting.load_and_plot_feasibility_from_json(
            str(tmp_path),
            "Test",
            solver_names=["SimulatedAnnealing"],
            save_path=str(tmp_path / "boundary.png"),
            show=False,
        )

    # Assert
    assert result["qubo_parameters"] == qubo_parameters
    assert result["feasibility_boundary"] == pytest.approx(sampleset.first.energy + test_network["rho"])
    assert (tmp_path / "boundary.png").exists()


def logged_run_vertex_costs(graph, vertex_cost: dict) -> dict:
    """The vertex costs the runs in logs/ were made with, from the costs centrality returns now.

    The logged runs predate the fix of SUSPECT-1 (issue #9), when centrality divided the degree centrality
    deg(i) / (n - 1) by n - 1 a second time. Their degree term was therefore deg(i) / (n - 1)**2.
    """
    n = graph.number_of_nodes()
    return {
        node: cost - graph.degree(node) / (n - 1) + graph.degree(node) / (n - 1) ** 2
        for node, cost in vertex_cost.items()
    }


def logged_run_base_dir(city: str) -> Path:
    """The folder whose Data/WDN_Data holds the network files the logged runs of city read.

    The Apulia, Fossolo and ZJ runs read files that were later corrected against their EPANET sources,
    and logs/run_inputs keeps those files; the Modena runs read the files in DATA_BASE_DIR.
    """
    if (RUN_INPUTS_DIR / "Data" / "WDN_Data" / f"{city}_WDN").is_dir():
        return RUN_INPUTS_DIR
    return DATA_BASE_DIR


def logged_runs() -> list:
    """Every JSON log under logs/ that records samples and QUBO parameters, as (city, path) pairs."""
    runs = []
    for path in sorted((REPO_ROOT / "logs").glob("*/*.json")):
        content = json.loads(path.read_text())
        if "samples" in content and "qubo_parameters" in content:
            runs.append(pytest.param(path.parent.name, path, id=f"{path.parent.name}/{path.name}"))
    return runs


@pytest.mark.parametrize("city,log_path", logged_runs())
def test__results_file_name__given_a_logged_run__is_the_name_of_its_json_file(city: str, log_path: Path) -> None:
    """Every logged run with samples follows the one naming convention, logs/<city>/<city>_<solver>.json (BUG-02, #10)."""
    # Arrange
    run = json.loads(log_path.read_text())

    # Act
    expected = results_io.results_file_name(city, run["solver"])

    # Assert
    assert log_path.name == expected
    assert run["city"] == city


def test__load_and_plot_feasibility_from_json__given_the_logged_fossolo_runs__loads_all_four_solvers(tmp_path) -> None:
    """The call that raised "No valid JSON files found" on logs/Fossolo before #10 (BUG-02)."""
    # Act
    with redirect_stdout(io.StringIO()):
        result = plotting.load_and_plot_feasibility_from_json(
            str(REPO_ROOT / "logs" / "Fossolo"), "Fossolo", save_path=str(tmp_path / "boundary.png"), show=False
        )

    # Assert
    assert result["solver_names"] == ["Leap Hybrid", "Quantum Annealing", "Simulated Annealing", "Tabu Search"]


@pytest.mark.parametrize("city,log_path", logged_runs())
def test__build_Q_matrix__given_a_logged_run__reproduces_the_logged_energies(city: str, log_path: Path) -> None:
    """Regression oracle: every logged energy must follow from the current code and the run's inputs.

    If build_Q_matrix changes, the energies in logs/ no longer describe the model the code builds, and
    this test says so. The logs use the vertex costs from before issue #9, which logged_run_vertex_costs
    rebuilds, and the Apulia, Fossolo and ZJ logs use the network files kept in logs/run_inputs, so they remain
    historical results until the runs are redone.
    """
    # Arrange
    base_dir = logged_run_base_dir(city)
    if not (base_dir / "Data" / "WDN_Data").is_dir():
        pytest.skip(f"no Data/WDN_Data in {base_dir}")
    run = json.loads(log_path.read_text())
    with redirect_stdout(io.StringIO()):
        coords, edges, water_consumption = network.WDN_network_data(city, base_dir=str(base_dir))
    graph = network.Construct_Graph(city, coords, edges)
    vertex_cost, edge_weight = network.centrality(graph, water_consumption)
    vertex_cost = logged_run_vertex_costs(graph, vertex_cost)
    parameters = run["qubo_parameters"]

    # Act
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, parameters["s"], parameters["rho"])

    # Assert
    assert parameters["num_variables"] == graph.number_of_nodes()
    X = np.array([[sample["solution"][str(i)] for i in range(graph.number_of_nodes())] for sample in run["samples"]],
                 dtype=float)
    rebuilt = np.einsum("ki,ij,kj->k", X, Q, X) + cQ
    logged = np.array([sample["energy"] for sample in run["samples"]])
    assert rebuilt.tolist() == pytest.approx(logged.tolist(), rel=LOGGED_ENERGY_RTOL, abs=1e-12)
