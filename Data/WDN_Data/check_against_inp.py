"""Check the hand-converted network files against the EPANET .inp file they were taken from.

For each network the three TXT files (``*_WDN_Nodes.txt``, ``*_WDN_Edges.txt`` and
``*_WDN_Water_Consumption.txt``) must describe the same graph and demands as the .inp file:

* one node row per junction, reservoir and tank, with the .inp coordinates;
* one edge row per pipe, pump and valve, with no repeated node pair;
* one consumption row per node: the junction's base demand from [JUNCTIONS] (or the sum of its
  [DEMANDS] entries, which replace it), in the .inp units and without the demand multiplier,
  and 0 for reservoirs and tanks.

Numeric .inp IDs become ``J-<id>`` for junctions and ``T-<id>`` for reservoirs and tanks, except
where ``LABELS`` says otherwise. Usage, from the repository root::

    python Data/WDN_Data/check_against_inp.py [--data-dir DIR] [NETWORK ...]

It prints one line per network and exits with status 1 if any network differs from its .inp file.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path

NETWORKS = {
    "Apulia": "Apulia_WDN/apulia.inp",
    "Apulian": "Apulian_WDN/apulia.inp",  # a copy of Apulia that the docstring examples load
    "Fossolo": "Fossolo_WDN/fossolo.inp",
    "ZJ": "ZJ_WDN/Zhi Jiang.inp",
    "Modena": "Modena_WDN/modena.inp",
    "Kentucky": "Kentucky_WDN/ky1.inp",
}
LABELS = {"Fossolo": {"37": "T-1"}}  # Fossolo's reservoir is called T-1 in the TXT files


def read_inp(path: Path) -> dict[str, list[list[str]]]:
    """The .inp file's sections as lists of whitespace-split rows, without comments or blank lines."""
    sections: dict[str, list[list[str]]] = {}
    current = None
    for line in path.read_text(encoding="latin-1").splitlines():
        text = line.split(";", 1)[0].strip()
        if not text:
            continue
        header = re.match(r"^\[(.+?)\]", text)
        if header:
            current = header.group(1).strip().upper()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(text.split())
    return sections


def read_rows(path: Path) -> list[list[str]]:
    """The rows of a TXT file after its header line, with surrounding spaces removed."""
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    return [[cell.strip() for cell in row] for row in rows if any(cell.strip() for cell in row)]


def finite(text: str) -> float | None:
    """The text as a float, or None when it is not a finite number."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def check_network(data_dir: Path, network: str) -> list[str]:
    """Every difference between a network's TXT files and its .inp file, as readable messages."""
    sections = read_inp(data_dir / NETWORKS[network])
    junctions = {row[0]: float(row[2]) if len(row) > 2 else 0.0 for row in sections.get("JUNCTIONS", [])}
    listed: dict[str, float] = {}
    for row in sections.get("DEMANDS", []):  # as in EPANET, these replace the [JUNCTIONS] demand of a listed junction
        listed[row[0]] = listed.get(row[0], 0.0) + float(row[1])
    junctions.update({node: demand for node, demand in listed.items() if node in junctions})
    sources = [row[0] for row in sections.get("RESERVOIRS", []) + sections.get("TANKS", [])]
    overrides = LABELS.get(network, {})

    def label(node: str) -> str:
        if node in overrides:
            return overrides[node]
        if node.isdigit():
            return f"J-{node}" if node in junctions else f"T-{node}"
        return node

    expected_nodes = {label(node) for node in [*junctions, *sources]}
    coordinates = {label(row[0]): (float(row[1]), float(row[2])) for row in sections.get("COORDINATES", [])}
    links = [row for name in ("PIPES", "PUMPS", "VALVES") for row in sections.get(name, [])]
    expected_edges = {frozenset((label(row[1]), label(row[2]))) for row in links}
    expected_demand = {label(node): demand for node, demand in junctions.items()}
    expected_demand.update({label(node): 0.0 for node in sources})

    prefix = data_dir / Path(NETWORKS[network]).parent / f"{network}_WDN"
    node_rows = read_rows(Path(f"{prefix}_Nodes.txt"))
    edge_rows = read_rows(Path(f"{prefix}_Edges.txt"))
    consumption_rows = read_rows(Path(f"{prefix}_Water_Consumption.txt"))
    consumption = {row[0]: finite(row[1]) for row in consumption_rows if len(row) >= 2}

    problems = []
    nodes = [row[0] for row in node_rows]
    if repeated := sorted(node for node, count in Counter(nodes).items() if count > 1):
        problems.append(f"repeated node rows {repeated}")
    if missing := sorted(expected_nodes - set(nodes)):
        problems.append(f"nodes missing from the node file {missing}")
    if extra := sorted(set(nodes) - expected_nodes):
        problems.append(f"nodes not in the .inp file {extra}")
    # The loaders read every row by position, so a missing or extra field shifts the columns.
    if bad := [row for row in node_rows if len(row) != 3 or finite(row[1]) is None or finite(row[2]) is None]:
        problems.append(f"node rows without exactly three fields or with coordinates that are not numbers {bad[:10]}")
    moved = [row[0] for row in node_rows if len(row) == 3 and row[0] in coordinates
             and (finite(row[1]), finite(row[2])) != coordinates[row[0]]]
    if moved:
        problems.append(f"coordinates differ for {moved[:10]}")

    if wide := [row for row in edge_rows if len(row) != 2]:
        problems.append(f"edge rows without exactly two fields {wide[:10]}")
    edges = Counter(frozenset(row[:2]) for row in edge_rows)
    if repeated := sorted(tuple(sorted(edge)) for edge, count in edges.items() if count > 1):
        problems.append(f"repeated edge rows {repeated}")
    if missing := sorted(tuple(sorted(edge)) for edge in expected_edges - set(edges)):
        problems.append(f"{len(missing)} links missing from the edge file {missing}")
    if extra := sorted(tuple(sorted(edge)) for edge in set(edges) - expected_edges):
        problems.append(f"{len(extra)} edges not in the .inp file {extra}")

    if missing := sorted(expected_nodes - set(consumption)):
        problems.append(f"nodes without a consumption row {missing}")
    # The loaders keep the last row of a node and read every row, so each of these can change a cost.
    if wide := [row for row in consumption_rows if len(row) != 2]:
        problems.append(f"consumption rows without exactly two fields {wide[:10]}")
    if repeated := sorted(node for node, count in Counter(row[0] for row in consumption_rows).items() if count > 1):
        problems.append(f"repeated consumption rows {repeated}")
    if extra := sorted(set(consumption) - expected_nodes):
        problems.append(f"consumption rows for nodes not in the .inp file {extra}")
    if nonfinite := sorted(node for node, value in consumption.items() if value is None):
        problems.append(f"consumption values that are not finite {nonfinite}")
    wrong = [(node, consumption[node], expected_demand[node]) for node in sorted(expected_demand)
             if consumption.get(node) is not None and abs(consumption[node] - expected_demand[node]) > 1e-9]
    if wrong:
        problems.append(f"{len(wrong)} consumption values differ (node, file, .inp) {wrong[:10]}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("networks", nargs="*", metavar="NETWORK", help=f"any of {', '.join(NETWORKS)} (default: all)")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="folder that holds the *_WDN folders (default: this file's folder)")
    args = parser.parse_args(argv)
    if unknown := sorted(set(args.networks) - set(NETWORKS)):
        parser.error(f"unknown network {unknown}; choose from {', '.join(NETWORKS)}")
    args.networks = args.networks or list(NETWORKS)
    failed = False
    for network in args.networks:
        problems = check_network(args.data_dir, network)
        failed |= bool(problems)
        print(f"{network}: " + ("matches its .inp file" if not problems else "; ".join(problems)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
