"""The network files of the five paper networks match their EPANET .inp files.

Runs Data/WDN_Data/check_against_inp.py from pytest, so a change to the TXT files that the checker would
flag fails the test suite. Test names follow test__function__given_condition__expected_outcome.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "Data" / "WDN_Data"
_SPEC = importlib.util.spec_from_file_location("check_against_inp", DATA_DIR / "check_against_inp.py")
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)


@pytest.mark.parametrize("network", sorted(checker.NETWORKS))
def test__check_network__given_a_committed_network__finds_no_difference(network: str) -> None:
    # Act / Assert
    assert checker.check_network(DATA_DIR, network) == []


def test__check_network__given_extra_repeated_and_nan_consumption_rows__reports_each(tmp_path: Path) -> None:
    """Each of these rows used to pass the checker. An extra row can change every cost through the
    largest demand, and a NaN makes every cost NaN."""
    # Arrange
    shutil.copytree(DATA_DIR / "Fossolo_WDN", tmp_path / "Fossolo_WDN")
    consumption = tmp_path / "Fossolo_WDN" / "Fossolo_WDN_Water_Consumption.txt"
    text = consumption.read_bytes().decode()
    text = text.replace("J-1,0.49", "J-1,nan", 1) + "J-999,500.0\r\nJ-2,1.04\r\n"
    consumption.write_text(text, newline="")

    # Act
    problems = checker.check_network(tmp_path, "Fossolo")

    # Assert
    assert any("not in the .inp file ['J-999']" in problem for problem in problems)
    assert any("repeated consumption rows ['J-2']" in problem for problem in problems)
    assert any("not finite ['J-1']" in problem for problem in problems)


def test__check_network__given_rows_with_the_wrong_number_of_fields_or_a_bad_coordinate__reports_each(
    tmp_path: Path,
) -> None:
    """The loaders read the TXT files by position, so an extra or missing field shifts every column."""
    # Arrange
    shutil.copytree(DATA_DIR / "Fossolo_WDN", tmp_path / "Fossolo_WDN")
    nodes = tmp_path / "Fossolo_WDN" / "Fossolo_WDN_Nodes.txt"
    edges = tmp_path / "Fossolo_WDN" / "Fossolo_WDN_Edges.txt"
    nodes.write_text(nodes.read_bytes().decode().replace("J-1, 7111.65, 7532.36", "J-1, 7111.65", 1)
                     .replace("J-2, 5679.61, 9538.83", "J-2, abc, 9538.83", 1), newline="")
    edges.write_text(edges.read_bytes().decode().replace("J-1, J-17", "J-1, J-17, 3", 1), newline="")

    # Act
    problems = checker.check_network(tmp_path, "Fossolo")

    # Assert
    node_problem = next(problem for problem in problems if problem.startswith("node rows without"))
    assert "'J-1'" in node_problem and "'J-2'" in node_problem
    assert any(problem.startswith("edge rows without exactly two fields") for problem in problems)
