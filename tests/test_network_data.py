"""The network files of the five paper networks match their EPANET .inp files.

Runs Data/WDN_Data/check_against_inp.py from pytest, so a change to the TXT files that the checker would
flag fails the test suite. It checks the same files the QKP instances are built from.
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
def test_committed_network_matches_its_inp_file(network: str) -> None:
    assert checker.check_network(DATA_DIR, network) == []


def test_checker_reports_extra_repeated_and_nan_consumption_rows(tmp_path: Path) -> None:
    """Each of these rows used to pass the checker. An extra row can change every cost through the
    largest demand, and a NaN makes every cost NaN."""
    shutil.copytree(DATA_DIR / "Fossolo_WDN", tmp_path / "Fossolo_WDN")
    consumption = tmp_path / "Fossolo_WDN" / "Fossolo_WDN_Water_Consumption.txt"
    text = consumption.read_bytes().decode()
    text = text.replace("J-1,0.49", "J-1,nan", 1) + "J-999,500.0\r\nJ-2,1.04\r\n"
    consumption.write_text(text, newline="")

    problems = checker.check_network(tmp_path, "Fossolo")

    assert any("not in the .inp file ['J-999']" in problem for problem in problems)
    assert any("repeated consumption rows ['J-2']" in problem for problem in problems)
    assert any("not finite ['J-1']" in problem for problem in problems)
