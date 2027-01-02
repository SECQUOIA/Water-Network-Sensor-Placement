"""Check whether the hard QKP instances fit on current quantum hardware.

Both checks run on an ordinary computer and use no quantum hardware time.

The gate-model check writes the instance as a QUBO, builds a one-layer QAOA
circuit from it and maps the circuit onto the 156-qubit IBM Heron r2 layout of
``FakeMarrakesh``, leaving out the couplers that the snapshot marks dead (CZ error
1). It reports the qubits, the two-qubit gates that Qiskit's level 3 transpiler
produced, and the chance that a run sees no two-qubit gate error, the product of
one minus the CZ error of each mapped gate. It also gives the CNOT count of
Qiskit's parity-network synthesis (GraySynth) with all-to-all connectivity. A
CNOT and phase circuit needs at least one CNOT per coupled pair.

The annealer check embeds a fully connected problem on the D-Wave Advantage
(Pegasus P16) and Advantage2 (Zephyr Z12,4) layouts, with every qubit working and
with 2%, 5% and 8% of them removed at random. It starts from the clique embedding of
``minorminer.busclique`` and then adds variables greedily in the unused qubits, so
the sizes it reports are problems that embed, not proven maxima. Each embedding is
written to ``clique_embeddings`` next to the results file and checked from scratch. The check also
measures how widely the instance's coefficients spread, since an annealer sets
every coefficient only to within about one percent of its full range.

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
which also times Gurobi on the smaller instances, needs ``gurobipy``. With
``--annealer-only`` it recomputes only the annealer rows and keeps the rest of the
file, which needs only ``dwave-networkx`` and ``minorminer``. With ``--gate-only`` it
recomputes only the gate-model rows, keeps their Gurobi times and the rest of the
file, and needs only ``qiskit`` and ``qiskit-ibm-runtime``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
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
MISSING_SHARES = (0.0, 0.02, 0.05, 0.08)
CERTIFICATE_DIR = Path("qkp/results/clique_embeddings")
LAYOUTS = {
    "Advantage (Pegasus P16)": ("pegasus", "dwave_networkx.pegasus_graph(16)"),
    "Advantage2 (Zephyr Z12,4)": ("zephyr", "dwave_networkx.zephyr_graph(12, 4)"),
}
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


def working_target(backend: Any) -> tuple[Any, set[tuple[int, int]]]:
    """Return a copy of a backend's target without its dead CZ couplers, and those couplers.

    A snapshot marks a dead coupler with CZ error 1 but keeps it in the target, so
    the transpiler would route gates through it.

    Args:
        backend: A ``qiskit-ibm-runtime`` fake backend.

    Returns:
        The working target and the set of dead directed qubit pairs.
    """
    from qiskit.transpiler import Target

    old = backend.target
    dead = {q for q, p in old["cz"].items() if p is not None and p.error is not None and p.error >= 1}
    new = Target(
        description=f"{backend.name} without dead couplers", num_qubits=old.num_qubits, dt=old.dt,
        granularity=old.granularity, min_length=old.min_length, pulse_alignment=old.pulse_alignment,
        acquire_alignment=old.acquire_alignment, qubit_properties=old.qubit_properties,
        concurrent_measurements=old.concurrent_measurements,
    )
    for name in old.operation_names:
        operation = old.operation_from_name(name)
        if isinstance(operation, type):
            new.add_instruction(operation, name=name)
            continue
        properties = dict(old[name])
        if name == "cz":
            properties = {q: p for q, p in properties.items() if q not in dead}
        new.add_instruction(operation, properties, name=name)
    return new, dead


def ibm_fit(circuit: Any, optimization_level: int = 3, seed: int = 0) -> dict[str, Any]:
    """Map a circuit onto the working couplers of ``FakeMarrakesh`` and measure it.

    Args:
        circuit: Circuit with at most 156 qubits.
        optimization_level: Qiskit preset optimization level.
        seed: Transpiler seed.

    Returns:
        The qubits, two-qubit gates and two-qubit depth after mapping, the number
        of dead couplers left out, the median CZ error of the working couplers and
        the chance that no mapped CZ gate fails, the product of one minus the error
        of each gate's coupler.
    """
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    target, dead = working_target(FakeMarrakesh())
    manager = generate_preset_pass_manager(
        optimization_level=optimization_level, target=target, seed_transpiler=seed
    )
    mapped = manager.run(circuit)
    pairs = [tuple(mapped.find_bit(q).index for q in inst.qubits) for inst in mapped.data if len(inst.qubits) == 2]
    chance = 1.0
    for pair in pairs:
        if pair in dead or pair not in target["cz"]:
            raise RuntimeError(f"mapped two-qubit gate on {pair}, which is not a working CZ coupler")
        chance *= 1 - target["cz"][pair].error
    errors = [p.error for p in target["cz"].values() if p and p.error is not None]
    return {
        "qubits": circuit.num_qubits,
        "two_qubit_gates": len(pairs),
        "two_qubit_depth": mapped.depth(lambda inst: len(inst.qubits) == 2),
        "dead_couplers_left_out": len({tuple(sorted(q)) for q in dead}),
        "median_cz_error": statistics.median(errors),
        "chance_no_cz_error": chance,
    }


def parity_network_cnots(linear: Linear, quadratic: Quadratic, num_vars: int) -> int:
    """Return the CNOT count of Qiskit's GraySynth for the circuit's ZZ rotations.

    GraySynth (``synth_cnot_phase_aam``) writes one ZZ rotation per coupled pair as
    a CNOT and phase circuit on a fully connected chip. Such a circuit needs at
    least one CNOT per coupled pair, since each CNOT puts at most one new pair
    parity on a wire.

    Args:
        linear: QUBO linear terms.
        quadratic: QUBO quadratic terms.
        num_vars: Number of binary variables.

    Returns:
        The number of CNOT gates.
    """
    from qiskit.synthesis import synth_cnot_phase_aam

    _, couplings, _ = ising(linear, quadratic, 0.0)
    pairs = sorted(pair for pair, c in couplings.items() if c)
    if not pairs:
        return 0
    parities = [[int(q in pair) for pair in pairs] for q in range(num_vars)]
    # GraySynth refuses a section size of 2 on two qubits.
    circuit = synth_cnot_phase_aam(parities, [1.0] * len(pairs), section_size=min(2, num_vars - 1))
    return int(circuit.count_ops().get("cx", 0))


def versions(packages: tuple[str, ...]) -> dict[str, str | None]:
    """Return the installed version of each package, or ``None`` when it is missing."""
    found: dict[str, str | None] = {}
    for package in packages:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    return found


def largest_clique(graph: Any) -> tuple[int, int]:
    """Return the size of the clique embedding that ``busclique`` finds.

    ``busclique`` returns the largest clique of its native construction, which is
    a fully connected problem that embeds but not necessarily the largest one.

    Args:
        graph: Pegasus or Zephyr graph from ``dwave_networkx``, possibly with
            qubits removed.

    Returns:
        The number of variables and the longest chain of physical qubits used
        for one variable.
    """
    embedding = busclique_embedding(graph)
    return len(embedding), max(len(chain) for chain in embedding.values())


def busclique_embedding(graph: Any) -> dict[int, list[int]]:
    """Return the clique embedding of ``minorminer.busclique`` with keys 0, 1, ...

    Args:
        graph: Pegasus or Zephyr graph from ``dwave_networkx``.

    Returns:
        Map from variable to its chain of physical qubits.
    """
    from minorminer import busclique

    embedding = busclique.busgraph_cache(graph).largest_clique()
    return {k: list(embedding[key]) for k, key in enumerate(sorted(embedding))}


def damaged_layout(layout: str, share: float, seed: int = 0) -> tuple[Any, list[int]]:
    """Build a D-Wave layout and remove a share of its qubits at random.

    Every qubit, in the layout's node order, draws one number from
    ``random.Random(seed)`` and is removed when the draw is below ``share``.

    Args:
        layout: ``"pegasus"`` for Pegasus P16 or ``"zephyr"`` for Zephyr Z12,4.
        share: Share of qubits to remove.
        seed: Seed for choosing which qubits to remove.

    Returns:
        The graph of working qubits and the sorted list of removed qubits.
    """
    import dwave_networkx as dnx

    graph = dnx.pegasus_graph(16) if layout == "pegasus" else dnx.zephyr_graph(12, 4)
    rng = random.Random(seed)
    removed = [q for q in list(graph.nodes) if rng.random() < share]
    graph.remove_nodes_from(removed)
    return graph, sorted(removed)


def is_clique_embedding(graph: Any, embedding: dict[Any, list[Any]]) -> bool:
    """Check that ``embedding`` embeds a fully connected problem in ``graph``.

    Every chain must be a nonempty, connected set of distinct qubits of ``graph``,
    no qubit may belong to two chains, and every pair of chains must share a coupler.

    Args:
        graph: ``networkx`` graph of working qubits.
        embedding: Map from variable to its chain of qubits.

    Returns:
        ``True`` when all of the above hold.
    """
    import networkx as nx

    owner: dict[Any, Any] = {}
    for var, chain in embedding.items():
        if not chain or len(set(chain)) != len(chain) or any(q not in graph or q in owner for q in chain):
            return False
        if not nx.is_connected(graph.subgraph(chain)):
            return False
        owner.update((q, var) for q in chain)
    coupled = {
        frozenset((owner[u], owner[v]))
        for u, v in graph.edges
        if u in owner and v in owner and owner[u] != owner[v]
    }
    n = len(embedding)
    return len(coupled) == n * (n - 1) // 2


def _new_chain(graph: Any, owner: dict[int, int], rng: random.Random, tries: int) -> set[int] | None:
    """Find a short chain of unused qubits that touches every existing chain.

    Args:
        graph: ``networkx`` graph of working qubits.
        owner: Map from used qubit to its variable.
        rng: Random source for the starting qubits and ties.
        tries: Number of starting qubits to try; the shortest chain wins.

    Returns:
        The qubits of the new chain, or ``None`` when no chain is found.
    """
    import networkx as nx

    variables = set(owner.values())
    free = [q for q in graph if q not in owner]
    free_set = set(free)
    touch = {q: frozenset(owner[v] for v in graph[q] if v in owner) for q in free}
    # Only a connected group of unused qubits that touches every chain can hold a new one.
    hosts = [
        comp for comp in nx.connected_components(graph.subgraph(free))
        if set().union(*(touch[q] for q in comp)) >= variables
    ]
    if not hosts:
        return None
    count = dict.fromkeys(variables, 0)
    for comp in hosts:
        for q in comp:
            for var in touch[q]:
                count[var] += 1
    rare = min(variables, key=lambda var: count[var])
    starts_rare = [q for comp in hosts for q in comp if rare in touch[q]]
    starts_any = [q for comp in hosts for q in comp]
    best = None
    for attempt in range(tries):
        chain = {rng.choice(starts_rare if attempt % 2 == 0 else starts_any)}
        need = variables - touch[next(iter(chain))]
        while need:
            # Grow through unused qubits to the nearest ones that touch a missing chain.
            parent = {q: None for q in chain}
            layer = list(chain)
            hit: list[int] = []
            while layer and not hit:
                nxt = []
                for u in layer:
                    for w in graph[u]:
                        if w in free_set and w not in parent:
                            parent[w] = u
                            nxt.append(w)
                layer = nxt
                hit = [w for w in layer if touch[w] & need]
            if not hit:
                break
            rng.shuffle(hit)
            w = max(hit, key=lambda q: len(touch[q] & need))
            while w not in chain:
                chain.add(w)
                need -= touch[w]
                w = parent[w]
        if need:
            continue
        # Drop qubits the chain can lose and stay connected and touching every chain.
        changed = True
        while changed:
            changed = False
            for q in sorted(chain, key=lambda q: len(touch[q])):
                rest = chain - {q}
                if rest and set().union(*(touch[r] for r in rest)) >= variables \
                        and nx.is_connected(graph.subgraph(rest)):
                    chain = rest
                    changed = True
                    break
        if best is None or len(chain) < len(best):
            best = chain
    return best


def extend_clique_embedding(
    graph: Any, embedding: dict[int, list[int]], seed: int = 0, tries: int = 24
) -> dict[int, list[int]]:
    """Add variables to a clique embedding until no new chain is found.

    The existing chains are never changed, and a new variable ``k`` gets the
    next key, so the first ``k`` chains of the result are themselves a clique
    embedding of ``k`` variables.

    Args:
        graph: ``networkx`` graph of working qubits.
        embedding: Clique embedding with keys 0, 1, ..., to extend.
        seed: Seed; the search for variable ``k`` uses ``seed + k``.
        tries: Starting qubits tried for each new chain.

    Returns:
        The extended embedding.
    """
    result = {int(k): sorted(v) for k, v in embedding.items()}
    owner = {q: var for var, chain in result.items() for q in chain}
    while True:
        chain = _new_chain(graph, owner, random.Random(seed + len(result)), tries)
        if chain is None:
            return result
        var = len(result)
        result[var] = sorted(chain)
        owner.update((q, var) for q in chain)


def dwave_fit(
    missing_shares: tuple[float, ...] = MISSING_SHARES,
    seed: int = 0,
    certificate_dir: Path | None = CERTIFICATE_DIR,
    needed: tuple[int, ...] = (150, 170),
) -> list[dict[str, Any]]:
    """Embed fully connected problems on the Advantage and Advantage2 layouts.

    For each layout and share of removed qubits, the ``busclique`` embedding is
    extended with :func:`extend_clique_embedding`. Two sizes are reported, the
    largest prefix whose chains are no longer than the longest ``busclique``
    chain, and the full extension. Both are problems that embed, so they are
    lower bounds on the largest one.

    Args:
        missing_shares: Shares of qubits removed at random to mimic dead qubits.
        seed: Seed for choosing which qubits to remove and for the extension.
        certificate_dir: Folder for one JSON file per row with the removed
            qubits and the extended embedding; ``None`` writes nothing.
        needed: Problem sizes to report the longest chain for, 150 and 170
            for the hard instance with the unbalanced and the slack penalty.

    Returns:
        One row per layout and share.
    """
    rows = []
    for name, (layout, graph_call) in LAYOUTS.items():
        for share in missing_shares:
            graph, removed = damaged_layout(layout, share, seed)
            start = busclique_embedding(graph)
            extended = extend_clique_embedding(graph, start, seed)
            if not is_clique_embedding(graph, extended):
                raise RuntimeError(f"invalid clique embedding for {name} at {share}")
            start_chain = max(len(chain) for chain in start.values())
            same_chain = len(start)
            while same_chain < len(extended) and len(extended[same_chain]) <= start_chain:
                same_chain += 1
            row = {
                "layout": name,
                "share_missing": share,
                "share_removed": len(removed) / (graph.number_of_nodes() + len(removed)),
                "working_qubits": graph.number_of_nodes(),
                "busclique_full_problem": len(start),
                "busclique_longest_chain": start_chain,
                "full_problem_same_chain": same_chain,
                "full_problem_extended": len(extended),
                "extended_longest_chain": max(len(chain) for chain in extended.values()),
                "longest_chain_for": {
                    str(k): max(len(extended[v]) for v in range(k)) if k <= len(extended) else None
                    for k in needed
                },
            }
            if certificate_dir is not None:
                path = Path(certificate_dir) / f"{layout}_{share:g}missing_K{len(extended)}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({
                    "layout": name,
                    "graph": graph_call,
                    "share_missing": share,
                    "removal_seed": seed,
                    "removed_qubits": removed,
                    "busclique_full_problem": len(start),
                    "embedding": {str(k): v for k, v in extended.items()},
                }) + "\n")
                row["certificate"] = path.as_posix()
            rows.append(row)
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
            row["parity_network_cnots"] = parity_network_cnots(linear, quadratic, num_vars)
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
    parser.add_argument("--annealer-only", action="store_true",
                        help="recompute only the annealer rows of an existing --out file")
    parser.add_argument("--gate-only", action="store_true",
                        help="recompute only the gate-model rows of an existing --out file, keeping their Gurobi times")
    args = parser.parse_args(argv)
    instance = json.loads(Path(args.instance).read_text())
    certificates = Path(args.out).parent / "clique_embeddings"
    needed = tuple(qubo(instance, method)[3] for method in ("unbalanced", "slack"))
    gate_packages = ("qiskit", "qiskit-ibm-runtime")
    annealer_packages = ("dwave-networkx", "minorminer")
    if args.annealer_only or args.gate_only:
        results = json.loads(Path(args.out).read_text())
        software = results.setdefault("software", {})
        if args.annealer_only:
            results["annealer_layouts"] = dwave_fit(certificate_dir=certificates, needed=needed)
            software |= versions(annealer_packages)
        if args.gate_only:
            old = {(row["items"], row["method"]): row for row in results["gate_model"]}
            rows = gate_model_rows(instance, tuple(args.sizes))
            for row in rows:
                row |= {k: v for k, v in old.get((row["items"], row["method"]), {}).items() if k.startswith("gurobi_")}
            results["gate_model"] = rows
            software |= versions(gate_packages)
        Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
        return
    results = {
        "instance": Path(args.instance).name,
        "software": versions(gate_packages + annealer_packages + (("gurobipy",) if args.gurobi else ())),
        "gate_model": gate_model_rows(instance, tuple(args.sizes), args.gurobi),
        "annealer_layouts": dwave_fit(certificate_dir=certificates, needed=needed),
        "coefficient_spread": coefficient_spread(instance),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
