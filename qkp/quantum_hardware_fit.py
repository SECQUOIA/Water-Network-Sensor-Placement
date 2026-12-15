"""Check whether the hard QKP instances fit on current quantum hardware.

Both checks run on an ordinary computer and use no quantum hardware time.

The gate-model check writes the instance as a QUBO, builds a one-layer QAOA
circuit from it and maps the circuit onto the 156-qubit IBM Heron r2 layout of
``FakeMarrakesh``. It reports the qubits, the two-qubit gates and the chance that
a run sees no two-qubit gate error at the backend's median CZ error.

The annealer check finds the largest fully connected problem that embeds on the
D-Wave Advantage (Pegasus P16) and Advantage2 (Zephyr Z12,4) layouts, with every
qubit working and with some removed at random. It also measures how widely the
instance's coefficients spread, since an annealer sets every coefficient only to
within about one percent of its full range.

The QUBO is written for minimization. The capacity constraint becomes either a
penalty on a slack variable, ``P (sum_i w_i x_i + sum_k b_k s_k - c)**2`` with
binary slack bits ``s_k``, or the unbalanced penalty of Montanez-Barrera et al.
(2022), ``-l1 h + l2 h**2`` with ``h = c - sum_i w_i x_i``, which needs no slack
qubits. The slack penalty ``P = 1 + sum_i v_i + sum p_ij`` exceeds any change in
the objective, so the QUBO minimum is the constrained optimum. The unbalanced
penalty gives no such guarantee, but its circuit has the same shape for any
positive ``l1`` and ``l2``.

Run ``python -m qkp.quantum_hardware_fit --gurobi 120`` from the repository root to
rewrite ``qkp/results/quantum_hardware_fit.json``. It needs ``qiskit``,
``qiskit-ibm-runtime``, ``dwave-networkx`` and ``minorminer``, and ``--gurobi``,
which also times Gurobi on the smaller instances, needs ``gurobipy``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

Linear = dict[int, float]
Quadratic = dict[tuple[int, int], float]

DEFAULT_INSTANCE = (
    "qkp/instances/multigroup_qkp_150items_cap1000000_10groups_q0.01_100pct_seed0.json"
)
DEFAULT_SIZES = (20, 30, 40, 50, 75, 100)
MISSING_SHARES = (0.0, 0.02, 0.05)
IBM_QUBITS = 156


def slack_bits(capacity: int) -> list[int]:
    """Return slack coefficients whose subset sums cover exactly 0 to ``capacity``.

    Args:
        capacity: Nonnegative knapsack capacity.

    Returns:
        Powers of two ``1, 2, 4, ...`` while they fit, then the remainder, so
        the coefficients add up to ``capacity``. Empty when ``capacity`` is 0.
    """
    bits: list[int] = []
    while sum(bits) + 2 ** len(bits) <= capacity:
        bits.append(2 ** len(bits))
    if capacity > sum(bits):
        bits.append(capacity - sum(bits))
    return bits


def _add_square(
    linear: Linear, quadratic: Quadratic, terms: dict[int, float], const: float, scale: float
) -> float:
    """Add ``scale * (sum_i terms[i] y_i + const)**2`` over binary ``y`` and return its constant."""
    keys = sorted(terms)
    for a, i in enumerate(keys):
        linear[i] = linear.get(i, 0.0) + scale * (terms[i] ** 2 + 2 * const * terms[i])
        for j in keys[a + 1 :]:
            quadratic[(i, j)] = quadratic.get((i, j), 0.0) + 2 * scale * terms[i] * terms[j]
    return scale * const**2


def _objective_terms(instance: dict[str, Any]) -> tuple[Linear, Quadratic, float]:
    """Return the negated QKP objective as QUBO terms to minimize."""
    linear: Linear = {i: -float(v) for i, v in enumerate(instance["values"]) if v}
    quadratic: Quadratic = {}
    for term in instance.get("quadratic_values", []):
        i, j = sorted(term["items"])
        quadratic[(i, j)] = quadratic.get((i, j), 0.0) - float(term["value"])
    return linear, quadratic, -float(instance.get("constant", 0.0))


def qubo(
    instance: dict[str, Any],
    method: str,
    strengths: tuple[float, float] = (1.0, 1.0),
) -> tuple[Linear, Quadratic, float, int]:
    """Write a QKP instance as a QUBO to minimize.

    Args:
        instance: QKP instance in the ``qkp/instances`` JSON format.
        method: ``"slack"`` for the exact slack penalty or ``"unbalanced"``
            for the unbalanced penalty without slack qubits.
        strengths: ``(l1, l2)`` for the unbalanced penalty.

    Returns:
        The linear terms, the quadratic terms keyed by ``(i, j)`` with
        ``i < j``, the constant and the number of binary variables. Items are
        variables ``0`` to ``n - 1`` and slack bits follow them.

    Raises:
        ValueError: If ``method`` is not ``"slack"`` or ``"unbalanced"``.
    """
    weights, capacity = instance["weights"], int(instance["capacity"])
    n = len(weights)
    linear, quadratic, constant = _objective_terms(instance)
    if method == "slack":
        bonuses = instance.get("quadratic_values", [])
        penalty = 1.0 + sum(map(abs, instance["values"])) + sum(abs(t["value"]) for t in bonuses)
        bits = slack_bits(capacity)
        terms = {i: float(w) for i, w in enumerate(weights)}
        terms |= {n + k: float(b) for k, b in enumerate(bits)}
        constant += _add_square(linear, quadratic, terms, -float(capacity), penalty)
        return linear, quadratic, constant, n + len(bits)
    if method == "unbalanced":
        l1, l2 = strengths
        h_terms = {i: -float(w) for i, w in enumerate(weights)}
        for i, w in h_terms.items():
            linear[i] = linear.get(i, 0.0) - l1 * w
        constant -= l1 * capacity
        constant += _add_square(linear, quadratic, h_terms, float(capacity), l2)
        return linear, quadratic, constant, n
    raise ValueError(f"Unknown method {method!r}; use 'slack' or 'unbalanced'.")


def qubo_energy(linear: Linear, quadratic: Quadratic, constant: float, x: list[int]) -> float:
    """Evaluate a QUBO at the binary assignment ``x``."""
    energy = constant + sum(c for i, c in linear.items() if x[i])
    return energy + sum(c for (i, j), c in quadratic.items() if x[i] and x[j])


def ising(
    linear: Linear, quadratic: Quadratic, constant: float
) -> tuple[Linear, Quadratic, float]:
    """Rewrite a QUBO in spins with ``x_i = (1 - z_i) / 2``.

    Args:
        linear: QUBO linear terms.
        quadratic: QUBO quadratic terms keyed by ``(i, j)`` with ``i < j``.
        constant: QUBO constant.

    Returns:
        The fields ``h``, the couplings ``J`` and the offset, so that the QUBO
        energy equals ``offset + sum_i h_i z_i + sum J_ij z_i z_j``.
    """
    fields: Linear = {}
    offset = constant
    for i, c in linear.items():
        fields[i] = fields.get(i, 0.0) - c / 2
        offset += c / 2
    couplings: Quadratic = {}
    for (i, j), c in quadratic.items():
        couplings[(i, j)] = c / 4
        fields[i] = fields.get(i, 0.0) - c / 4
        fields[j] = fields.get(j, 0.0) - c / 4
        offset += c / 4
    return fields, couplings, offset


def qaoa_circuit(linear: Linear, quadratic: Quadratic, num_vars: int) -> Any:
    """Build a one-layer QAOA circuit for a QUBO, with one qubit per variable.

    Args:
        linear: QUBO linear terms.
        quadratic: QUBO quadratic terms.
        num_vars: Number of binary variables.

    Returns:
        A ``qiskit`` ``QAOAAnsatz`` with one ``ZZ`` rotation per coupled pair.
    """
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit.quantum_info import SparsePauliOp

    fields, couplings, _ = ising(linear, quadratic, 0.0)
    # The ZZ terms commute, but their order guides routing. Sorted pairs route with about
    # two thirds of the two-qubit gates that the instance's bonus order needs.
    terms = [("ZZ", [i, j], c) for (i, j), c in sorted(couplings.items()) if c]
    terms += [("Z", [i], c) for i, c in sorted(fields.items()) if c]
    return QAOAAnsatz(SparsePauliOp.from_sparse_list(terms, num_qubits=num_vars), reps=1)


def ibm_fit(circuit: Any, optimization_level: int = 3, seed: int = 0) -> dict[str, Any]:
    """Map a circuit onto the IBM Heron r2 layout of ``FakeMarrakesh`` and measure it.

    Args:
        circuit: Circuit with at most 156 qubits.
        optimization_level: Qiskit preset optimization level.
        seed: Transpiler seed.

    Returns:
        The qubits, two-qubit gates and two-qubit depth after mapping, the
        median CZ error of the backend snapshot and the chance that no CZ gate
        fails at that error.
    """
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    backend = FakeMarrakesh()
    errors = [p.error for p in backend.target["cz"].values() if p and p.error is not None]
    manager = generate_preset_pass_manager(
        optimization_level=optimization_level, backend=backend, seed_transpiler=seed
    )
    mapped = manager.run(circuit)
    two_qubit = sum(1 for inst in mapped.data if len(inst.qubits) == 2)
    median_error = statistics.median(errors)
    return {
        "qubits": circuit.num_qubits,
        "two_qubit_gates": two_qubit,
        "two_qubit_depth": mapped.depth(lambda inst: len(inst.qubits) == 2),
        "median_cz_error": median_error,
        "chance_no_cz_error": (1 - median_error) ** two_qubit,
    }


def largest_clique(graph: Any) -> tuple[int, int]:
    """Return the largest fully connected problem that embeds on a D-Wave layout.

    Args:
        graph: Pegasus or Zephyr graph from ``dwave_networkx``, possibly with
            qubits removed.

    Returns:
        The number of variables and the longest chain of physical qubits used
        for one variable.
    """
    from minorminer import busclique

    embedding = busclique.busgraph_cache(graph).largest_clique()
    return len(embedding), max(len(chain) for chain in embedding.values())


def dwave_fit(
    missing_shares: tuple[float, ...] = MISSING_SHARES, seed: int = 0
) -> list[dict[str, Any]]:
    """Find the largest fully connected problem on the Advantage and Advantage2 layouts.

    Args:
        missing_shares: Shares of qubits removed at random to mimic dead qubits.
        seed: Seed for choosing which qubits to remove.

    Returns:
        One row per layout and share, with the working qubits, the largest
        fully connected problem and its longest chain.
    """
    import dwave_networkx as dnx

    layouts = {
        "Advantage (Pegasus P16)": lambda: dnx.pegasus_graph(16),
        "Advantage2 (Zephyr Z12,4)": lambda: dnx.zephyr_graph(12, 4),
    }
    rows = []
    for name, make in layouts.items():
        for share in missing_shares:
            graph = make()
            rng = random.Random(seed)
            graph.remove_nodes_from([q for q in list(graph.nodes) if rng.random() < share])
            size, chain = largest_clique(graph)
            rows.append({
                "layout": name,
                "share_missing": share,
                "working_qubits": graph.number_of_nodes(),
                "largest_full_problem": size,
                "longest_chain": chain,
            })
    return rows


def coefficient_spread(instance: dict[str, Any]) -> dict[str, Any]:
    """Count the values and bonuses that fall below one percent of the largest.

    Args:
        instance: QKP instance with ``best_known_solution`` or ``optimal_solution``.

    Returns:
        Counts of item values under one percent of the largest value, of such
        items in the recorded solution, and of pair bonuses under one percent
        of the largest bonus, plus the largest bonus coupling as a share of the
        largest coupling in the exact slack QUBO.
    """
    values = instance["values"]
    bonuses = [t["value"] for t in instance.get("quadratic_values", [])]
    top_value, top_bonus = max(values), max(bonuses, default=0)
    chosen = instance.get("best_known_solution", instance.get("optimal_solution", []))
    _, couplings, _ = ising({}, qubo(instance, "slack")[1], 0.0)
    return {
        "items": len(values),
        "smallest_value": min(values),
        "largest_value": top_value,
        "items_under_1pct_of_largest_value": sum(v < 0.01 * top_value for v in values),
        "chosen_items": len(chosen),
        "chosen_items_under_1pct": sum(values[i] < 0.01 * top_value for i in chosen),
        "bonuses": len(bonuses),
        "bonuses_under_1pct_of_largest_bonus": sum(b < 0.01 * top_bonus for b in bonuses),
        "slack_largest_bonus_over_largest_coupling": (top_bonus / 4)
        / max(abs(c) for c in couplings.values()),
    }


def gurobi_time(instance: dict[str, Any], time_limit: float) -> dict[str, Any]:
    """Time Gurobi on an instance, from building the model to proving optimality.

    Args:
        instance: QKP instance in the ``qkp/instances`` JSON format.
        time_limit: Gurobi time limit in seconds.

    Returns:
        Whether Gurobi proved optimality and the elapsed seconds.
    """
    from qkp.multigroup_qkp_generation import solve_with_incumbent_log

    start = time.monotonic()
    solved = solve_with_incumbent_log(instance, time_limit)
    return {"gurobi_proven": solved["proven_optimal"], "gurobi_seconds": time.monotonic() - start}


def gate_model_rows(
    instance: dict[str, Any], sizes: tuple[int, ...], gurobi_limit: float | None = None
) -> list[dict[str, Any]]:
    """Measure the circuits for the instance and for smaller instances of the same recipe.

    Args:
        instance: The hard instance to check.
        sizes: Item counts of smaller instances built with the same settings
            (capacity 1,000,000, 10 groups, pair strength 0.01, density 100%, seed 0).
        gurobi_limit: If given, also time Gurobi on each smaller instance.

    Returns:
        One row per circuit. Rows with more than 156 qubits give only the qubit
        and coupled-pair counts, since no IBM chip of this generation fits them.
    """
    from qkp.multigroup_qkp_generation import multigroup_qkp_instance

    smaller = [multigroup_qkp_instance(n, 1_000_000, 10, 0.01, 100, 0) for n in sizes]
    cases = [(case, "unbalanced", True) for case in smaller]
    cases += [(instance, "unbalanced", False), (instance, "slack", False)]
    rows = []
    for case, method, small in cases:
        linear, quadratic, _, num_vars = qubo(case, method)
        row = {"items": len(case["values"]), "method": method, "qubits": num_vars,
               "coupled_pairs": len(quadratic)}
        if num_vars <= IBM_QUBITS:
            row |= ibm_fit(qaoa_circuit(linear, quadratic, num_vars))
        if small and gurobi_limit is not None:
            row |= gurobi_time(case, gurobi_limit)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    """Run both checks and write the results as JSON.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instance", default=DEFAULT_INSTANCE)
    parser.add_argument("--sizes", type=int, nargs="*", default=list(DEFAULT_SIZES))
    parser.add_argument("--out", default="qkp/results/quantum_hardware_fit.json")
    parser.add_argument("--gurobi", type=float, metavar="SECONDS",
                        help="also time Gurobi on the smaller instances with this limit")
    args = parser.parse_args(argv)
    instance = json.loads(Path(args.instance).read_text())
    results = {
        "instance": Path(args.instance).name,
        "gate_model": gate_model_rows(instance, tuple(args.sizes), args.gurobi),
        "annealer_layouts": dwave_fit(),
        "coefficient_spread": coefficient_spread(instance),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
