"""Tests for migrate_logs.py, which moves flat logs/<city>_<solver>.* files into logs/<city>/ folders.

The second test is a contract test between two modules: files the notebook saves, once migrated, must
still be readable by the function that plots them.

Test names follow test__function__given_condition__expected_outcome. Tests marked xfail document a
confirmed bug listed in docs/code_review.md; delete the marker when the bug is fixed.
"""

from __future__ import annotations

import migrate_logs
import pytest

from src import plotting, results_io


def test__migrate_logs_to_city_folders__given_flat_city_files__moves_each_into_its_city_folder_under_its_name(
    tmp_path,
) -> None:
    # Arrange
    names = ["Fossolo_TabuSearch.json", "Fossolo_TabuSearch.log", "Fossolo_ZJ_Notes.txt", "ZJ_LeapHybrid.json"]
    for name in names:
        (tmp_path / name).write_text("{}")

    # Act
    migrate_logs.migrate_logs_to_city_folders(str(tmp_path))

    # Assert
    assert sorted(p.name for p in (tmp_path / "Fossolo").iterdir()) == [
        "Fossolo_TabuSearch.json",
        "Fossolo_TabuSearch.log",
        "Fossolo_ZJ_Notes.txt",
    ]
    assert [p.name for p in (tmp_path / "ZJ").iterdir()] == ["ZJ_LeapHybrid.json"]
    assert not any(p.is_file() for p in tmp_path.iterdir())


def test__migrate_logs_to_city_folders__given_saved_solver_runs__keeps_them_loadable_for_plotting(tmp_path) -> None:
    """Regression test for BUG-02 (#10): migrated runs used to lose the '<city>_' prefix the loader expects."""
    # Arrange
    for solver, energies in [("SimulatedAnnealing", [2.0, 3.0]), ("TabuSearch", [1.5])]:
        samples = [{"solution": {"0": 1}, "energy": e, "num_occurrences": 1} for e in energies]
        results_io.save_results_json(
            {}, "Fossolo", solver, str(tmp_path), sample_data=samples, qubo_parameters={"rho": 4.0, "s": 1}
        )

    # Act
    migrate_logs.migrate_logs_to_city_folders(str(tmp_path))
    result = plotting.load_and_plot_feasibility_from_json(
        str(tmp_path / "Fossolo"),
        "Fossolo",
        solver_names=["SimulatedAnnealing", "TabuSearch"],
        save_path=str(tmp_path / "boundary.png"),
        show=False,
    )

    # Assert
    assert result["feasibility_boundary"] == pytest.approx(5.5)


def test__migrate_logs_to_city_folders__given_a_destination_that_already_exists__refuses_and_moves_nothing(
    tmp_path,
) -> None:
    """A flat log must never replace the canonical logs/<city>/<city>_<solver>.json that save_results_json wrote."""
    # Arrange
    (tmp_path / "Fossolo").mkdir()
    (tmp_path / "Fossolo" / "Fossolo_TabuSearch.json").write_text('{"src": "canonical"}')
    (tmp_path / "Fossolo_TabuSearch.json").write_text('{"src": "flat"}')
    (tmp_path / "ZJ_LeapHybrid.json").write_text('{"src": "zj"}')

    # Act
    with pytest.raises(FileExistsError, match="Fossolo_TabuSearch.json"):
        migrate_logs.migrate_logs_to_city_folders(str(tmp_path))

    # Assert
    assert (tmp_path / "Fossolo" / "Fossolo_TabuSearch.json").read_text() == '{"src": "canonical"}'
    assert (tmp_path / "Fossolo_TabuSearch.json").read_text() == '{"src": "flat"}'
    assert (tmp_path / "ZJ_LeapHybrid.json").exists()
    assert not (tmp_path / "ZJ").exists()
