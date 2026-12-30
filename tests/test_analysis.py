"""Unit tests for src/analysis.py: turning samples into the tables and metrics the notebook plots
(probability tables, binning, time to solution, feasibility boundary, approximation gap).

Test names follow test__function__given_condition__expected_outcome. Tests marked xfail document a
confirmed bug listed in docs/code_review.md; delete the marker when the bug is fixed.
"""

from __future__ import annotations

import math

import dimod
import numpy as np
import pandas as pd
import pytest

from src import analysis


def probability_table(energy_to_probability: dict) -> pd.DataFrame:
    """Builds the table every function here consumes: Energy as the index, one Probability column."""
    table = pd.DataFrame({"Probability": list(energy_to_probability.values())}, index=list(energy_to_probability))
    table.index.name = "Energy"
    return table


# Three samples, two of which share an energy, in the format extract_sample_data writes to JSON.
SAMPLES = [
    {"solution": {"0": 1, "1": 0}, "energy": 2.0, "num_occurrences": 3},
    {"solution": {"0": 0, "1": 1}, "energy": 1.0, "num_occurrences": 1},
    {"solution": {"0": 1, "1": 1}, "energy": 2.0, "num_occurrences": 4},
]


# =============================================================================
# samples_to_df and sampleset_to_df
# =============================================================================


def test__samples_to_df__given_samples__returns_probabilities_that_sum_to_one() -> None:
    # Act
    table = analysis.samples_to_df(SAMPLES)

    # Assert
    assert table["Probability"].sum() == pytest.approx(1.0)


def test__samples_to_df__given_samples_sharing_an_energy__merges_them_into_one_row() -> None:
    # Act
    table = analysis.samples_to_df(SAMPLES)

    # Assert
    assert list(table.index) == [1.0, 2.0]  # sorted from lowest energy
    assert table.loc[2.0, "Probability"] == pytest.approx(7 / 8)
    assert table.index.name == "Energy"


def test__sampleset_to_df__given_the_same_samples_as_a_dict__agrees_with_samples_to_df() -> None:
    # Differential oracle: two functions in src/analysis.py build the same table from two input formats.

    # Arrange
    as_dict = {
        "energy": [sample["energy"] for sample in SAMPLES],
        "num_occurrences": [sample["num_occurrences"] for sample in SAMPLES],
    }

    # Act
    from_dict = analysis.sampleset_to_df(as_dict, imported=True)
    from_samples = analysis.samples_to_df(SAMPLES)

    # Assert
    pd.testing.assert_frame_equal(from_dict, from_samples)


def test__sampleset_to_df__given_a_dimod_sampleset__weights_each_energy_by_its_occurrences() -> None:
    # Arrange
    sampleset = dimod.SampleSet.from_samples(
        [{0: 1}, {0: 0}], vartype="BINARY", energy=[5.0, 0.0], num_occurrences=[1, 3]
    )

    # Act
    table = analysis.sampleset_to_df(sampleset)

    # Assert
    assert table.loc[0.0, "Probability"] == pytest.approx(0.75)
    assert table.loc[5.0, "Probability"] == pytest.approx(0.25)


# =============================================================================
# sum_infeas_soln
# =============================================================================


def test__sum_infeas_soln__given_energies_above_the_threshold__collapses_them_into_one_row_at_the_threshold() -> None:
    # Arrange
    table = probability_table({1.0: 0.5, 150.0: 0.3, 900.0: 0.2})

    # Act
    result = analysis.sum_infeas_soln(table, threshold=100)

    # Assert
    assert list(result.index) == [1.0, 100]
    assert result.loc[100, "Probability"] == pytest.approx(0.5)
    assert result["Probability"].sum() == pytest.approx(1.0)


@pytest.mark.xfail(reason="BUG-11: an energy equal to the threshold appears twice in the result index")
def test__sum_infeas_soln__given_an_energy_equal_to_the_threshold__returns_unique_energies() -> None:
    # Arrange
    table = probability_table({1.0: 0.5, 100.0: 0.5})

    # Act
    result = analysis.sum_infeas_soln(table, threshold=100)

    # Assert
    assert result.index.is_unique


# =============================================================================
# bin_energy_levels
# =============================================================================


def test__bin_energy_levels__given_energies_in_one_bin__merges_their_probabilities() -> None:
    # Arrange
    table = probability_table({1.01: 0.25, 1.04: 0.25, 2.55: 0.5})

    # Act
    binned = analysis.bin_energy_levels(table, bin_size=0.1)

    # Assert
    assert list(binned.index) == pytest.approx([1.0, 2.5])
    assert binned["Probability"].sum() == pytest.approx(1.0)


@pytest.mark.xfail(
    reason="BUG-08: floor division on floats puts edge values in the bin below (0.3 // 0.1 == 2.0)",
    raises=AssertionError,
)
@pytest.mark.parametrize("energy", [0.3, 0.7, 2.3])
def test__bin_energy_levels__given_an_energy_on_a_bin_edge__keeps_it_in_its_own_bin(energy: float) -> None:
    # Arrange
    table = probability_table({energy: 1.0})

    # Act
    binned = analysis.bin_energy_levels(table, bin_size=0.1)

    # Assert
    assert list(binned.index) == pytest.approx([energy])


# =============================================================================
# calculate_tts
# =============================================================================


def test__calculate_tts__given_half_the_reads_optimal__scales_the_time_of_one_read_to_99_percent_confidence() -> None:
    """Known oracle: 10 reads in 2 s take t = 0.2 s each, so TTS = 0.2 log(1 - 0.99) / log(1 - 0.5)."""
    # Arrange
    samples = [({"a": 1, "b": 0}, 1.0, 5), ({"a": 0, "b": 1}, 3.0, 5)]

    # Act
    tts_opt, tts_fea, p_opt, p_fea = analysis.calculate_tts(samples, s=1, energy_threshold=1.0, exec_time=2.0)

    # Assert
    assert p_opt == pytest.approx(0.5)
    assert p_fea == pytest.approx(1.0)
    assert tts_opt == pytest.approx(0.2 * math.log(0.01) / math.log(0.5))
    assert tts_fea == pytest.approx(0.2)  # every read is feasible: one read is enough


def test__calculate_tts__given_one_optimal_read_in_a_thousand__uses_the_time_of_one_read_not_of_all() -> None:
    """Regression (#13): 1000 reads in 1000 s with one optimal read give t = 1 s and p = 0.001, so
    TTS = log(0.01) / log(0.999), about 4603 s. With the time of all reads it was 1000 times larger."""
    # Arrange
    samples = [({"a": 1, "b": 0}, 1.0, 1), ({"a": 1, "b": 0}, 3.0, 999)]

    # Act
    tts_opt, _, p_opt, _ = analysis.calculate_tts(samples, s=1, energy_threshold=1.0, exec_time=1000.0)

    # Assert
    assert p_opt == pytest.approx(0.001)
    assert tts_opt == pytest.approx(math.log(0.01) / math.log(0.999))
    assert tts_opt == pytest.approx(4602.87, rel=1e-5)


@pytest.mark.parametrize(
    ("p", "expected"),
    [(1.0, 3.0), (0.0, math.inf), (0.5, 3.0 * math.log(0.01) / math.log(0.5)), (0.99, 3.0), (0.999, 3.0)],
)
def test__tts_99__given_a_success_probability__returns_the_time_for_99_percent_confidence(p, expected) -> None:
    """Known oracle: one read of 3 s; at p = 0.99 a single read already reaches 99% confidence."""
    # Act
    tts = analysis.tts_99(3.0, p)

    # Assert
    assert tts == pytest.approx(expected)


@pytest.mark.parametrize("p", [0.991, 0.995, 0.999, 0.999999])
def test__tts_99__given_p_above_99_percent__returns_one_run_not_less(p) -> None:
    """Known oracle: above p = 0.99 one run already gives 99% confidence, and no run takes less than one run."""
    # Act
    tts = analysis.tts_99(3.0, p)

    # Assert
    assert tts == 3.0


def test__tts_99__given_p_far_below_1e_16__stays_finite_without_a_warning() -> None:
    """Known oracle: for tiny p, log(1 - p) is about -p, so TTS is about t log(100) / p."""
    # Act
    with np.errstate(all="raise"):
        tts = analysis.tts_99(1.0, 1e-17)

    # Assert
    assert tts == pytest.approx(math.log(100) / 1e-17, rel=1e-9)


@pytest.mark.parametrize(("t", "p"), [(1.0, math.nan), (-2.0, 0.5), (0.0, 0.5), (math.inf, 0.5), (math.nan, 0.5)])
def test__tts_99__given_a_nan_probability_or_a_time_that_is_not_positive__raises(t, p) -> None:
    # Act / Assert
    with pytest.raises(ValueError):
        analysis.tts_99(t, p)


def test__calculate_tts__given_no_read_reaches_the_threshold__returns_infinite_time() -> None:
    # Arrange
    samples = [({"a": 1, "b": 1}, 9.0, 10)]

    # Act
    tts_opt, tts_fea, p_opt, p_fea = analysis.calculate_tts(samples, s=1, energy_threshold=1.0, exec_time=2.0)

    # Assert
    assert p_opt == 0 and p_fea == 0
    assert math.isinf(tts_opt) and math.isinf(tts_fea)


def test__calculate_tts__given_a_dimod_sampleset__reads_samples_energies_and_occurrences() -> None:
    # Arrange
    sampleset = dimod.SampleSet.from_samples(
        [{"a": 1, "b": 0}, {"a": 1, "b": 1}], vartype="BINARY", energy=[1.0, 4.0], num_occurrences=[3, 1]
    )

    # Act
    _, _, p_opt, p_fea = analysis.calculate_tts(sampleset, s=1, energy_threshold=1.0, exec_time=1.0)

    # Assert
    assert p_opt == pytest.approx(0.75)
    assert p_fea == pytest.approx(0.75)


def test__calculate_tts__given_a_dimod_read_with_151_sensors__counts_it_as_feasible_at_s_151() -> None:
    """dimod stores sample values as int8, so an uncast sum of 151 ones wraps around to -105."""
    # Arrange
    sampleset = dimod.SampleSet.from_samples([{i: 1 for i in range(151)}], vartype="BINARY", energy=[0.0])

    # Act
    _, _, p_opt, p_fea = analysis.calculate_tts(sampleset, s=151, energy_threshold=0.0, exec_time=1.0)

    # Assert
    assert p_fea == 1.0
    assert p_opt == 1.0


def test__calculate_tts__given_an_infeasible_read_tied_with_the_optimum__does_not_count_it_as_optimal() -> None:
    """With a small penalty an infeasible read can reach the optimal energy, but it is not a solution."""
    # Arrange
    samples = [({"a": 1, "b": 1}, 2.0, 1)]  # two sensors where s = 1, at the optimal energy

    # Act
    tts_opt, _, p_opt, p_fea = analysis.calculate_tts(samples, s=1, energy_threshold=2.0, exec_time=1.0)

    # Assert
    assert p_fea == 0 and p_opt == 0
    assert math.isinf(tts_opt)


def test__calculate_tts__given_array_samples__counts_only_reads_with_s_sensors_as_feasible() -> None:
    """Regression test for BUG-06 (#10): array samples used to count as feasible whatever their sensor count."""
    # Arrange
    samples = [(np.array([1, 1, 0]), 1.0, 5), (np.array([1, 0, 0]), 2.0, 5)]

    # Act
    _, _, _, p_fea = analysis.calculate_tts(samples, s=2, energy_threshold=1.0, exec_time=1.0)

    # Assert
    assert p_fea == pytest.approx(0.5)


@pytest.mark.parametrize(
    "first,second",
    [([1, 1, 0], [1, 0, 0]), ((1, 1, 0), (1, 0, 0)), ({0: 1, 1: 1, 2: 0}, {0: 1, 1: 0, 2: 0})],
    ids=["lists", "tuples", "dicts"],
)
def test__calculate_tts__given_list_tuple_or_dict_samples__counts_only_reads_with_s_sensors_as_feasible(
    first, second
) -> None:
    # Arrange: the first sample places 2 sensors (feasible for s = 2), the second places 1.
    samples = [(first, 1.0, 1), (second, 2.0, 3)]

    # Act
    _, _, _, p_fea = analysis.calculate_tts(samples, s=2, energy_threshold=1.0, exec_time=1.0)

    # Assert
    assert p_fea == pytest.approx(0.25)


def test__calculate_tts__given_the_data_view_of_a_sampleset__counts_its_sensors() -> None:
    """The notebook (cells 48 to 51) passes sampleset.data([...]), a generator of named tuples."""
    # Arrange
    sampleset = dimod.SampleSet.from_samples(
        [[1, 1, 0], [1, 0, 0]], vartype="BINARY", energy=[1.0, 2.0], num_occurrences=[1, 3]
    )

    # Act
    _, _, _, p_fea = analysis.calculate_tts(
        sampleset.data(["sample", "energy", "num_occurrences"]), s=2, energy_threshold=1.0, exec_time=1.0
    )

    # Assert
    assert p_fea == pytest.approx(0.25)


def test__calculate_tts__given_an_inequality_budget__counts_reads_with_at_most_s_sensors_as_feasible() -> None:
    # Arrange: 0, 1, 2 and 3 sensors; with s = 2, three of the four reads are feasible.
    samples = [([0, 0, 0], 5.0, 1), ([1, 0, 0], 5.0, 1), ([1, 1, 0], 5.0, 1), ([1, 1, 1], 5.0, 1)]

    # Act
    _, _, _, p_fea = analysis.calculate_tts(samples, s=2, energy_threshold=1.0, exec_time=1.0, budget="inequality")

    # Assert
    assert p_fea == pytest.approx(0.75)


@pytest.mark.parametrize(
    "sample",
    [[1, 0, 0, 1, 1], {0: 1, 1: 0, 2: 0, 3: 1, 4: 1}, {"0": 1, "1": 0, "2": 0, "3": 1, "4": 1}],
    ids=["list", "dimod_labels", "json_labels"],
)
def test__calculate_tts__given_num_nodes__does_not_count_the_slack_bits_as_sensors(sample) -> None:
    """Three nodes (one sensor) and two slack bits set to 1: the read places 1 sensor, not 3."""
    # Act
    _, _, _, p_fea = analysis.calculate_tts(
        [(sample, 1.0, 1)], s=1, energy_threshold=1.0, exec_time=1.0, budget="inequality", num_nodes=3
    )

    # Assert
    assert p_fea == pytest.approx(1.0)


def test__calculate_tts__given_an_unknown_budget__raises_value_error() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="budget"):
        analysis.calculate_tts([([1], 1.0, 1)], s=1, energy_threshold=1.0, exec_time=1.0, budget="<=")


# =============================================================================
# run_time_seconds and calculate_tts_seconds (BUG-07, #10)
# =============================================================================

# Timing records as the notebook saves them, copied from the Apulia logs in logs/Apulia.
SIMULATED_ANNEALING_TIMING = {"total_time_seconds": 1.7562079429626465}
LEAP_TIMING = {"run_time_microseconds": 2995764, "run_time_seconds": 2.995764}
QUANTUM_ANNEALING_TIMING = {
    "total_time_seconds": 0.5470223426818848,
    "qpu_access_time_microseconds": 443522.76,
    "qpu_access_time_seconds": 0.44352276,
}


@pytest.mark.parametrize(
    "solver_name,timing,seconds",
    [
        ("SimulatedAnnealing", SIMULATED_ANNEALING_TIMING, 1.7562079429626465),
        ("TabuSearch", {"total_time_seconds": 76.57024359703064}, 76.57024359703064),
        ("LeapHybrid", LEAP_TIMING, 2.995764),  # 2,995,764 microseconds
        ("QuantumAnnealing", QUANTUM_ANNEALING_TIMING, 0.44352276),  # QPU access time, not wall clock
    ],
)
def test__run_time_seconds__given_a_logged_timing_record__returns_the_run_time_in_seconds(
    solver_name: str, timing: dict, seconds: float
) -> None:
    """Known oracle: the notebook saved each D-Wave time in seconds next to the microseconds it reads."""
    # Act
    result = analysis.run_time_seconds(solver_name, timing)

    # Assert
    assert result == pytest.approx(seconds)


def test__run_time_seconds__given_an_unknown_solver__raises_value_error() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="Gurobi"):
        analysis.run_time_seconds("Gurobi", SIMULATED_ANNEALING_TIMING)


def test__run_time_seconds__given_a_record_without_the_solver_field__raises_key_error() -> None:
    """A Leap record that only has seconds is refused rather than guessed: the field names the unit."""
    # Act / Assert
    with pytest.raises(KeyError, match="run_time_microseconds"):
        analysis.run_time_seconds("LeapHybrid", {"run_time_seconds": 2.995764})


@pytest.mark.parametrize("run_time", [0, None])
def test__run_time_seconds__given_a_missing_leap_run_time__raises_value_error(run_time) -> None:
    """A Leap record written with info.get("run_time", 0) would otherwise give a TTS of zero seconds."""
    # Act / Assert
    with pytest.raises(ValueError, match="run_time_microseconds"):
        analysis.run_time_seconds("LeapHybrid", {"run_time_microseconds": run_time})


def test__calculate_tts_seconds__given_a_leap_run__returns_seconds_not_microseconds() -> None:
    """Known oracle: half of 10 reads optimal in 2,000,000 us = 2 s, so t = 0.2 s and TTS = 0.2 log(0.01) / log(0.5) s."""
    # Arrange
    samples = [({"a": 1, "b": 0}, 1.0, 5), ({"a": 0, "b": 1}, 3.0, 5)]
    timing = {"run_time_microseconds": 2_000_000}

    # Act
    tts_opt, tts_fea, p_opt, p_fea = analysis.calculate_tts_seconds(samples, 1, 1.0, "LeapHybrid", timing)

    # Assert
    assert tts_opt == pytest.approx(0.2 * math.log(0.01) / math.log(0.5))
    assert tts_fea == pytest.approx(0.2)
    assert (p_opt, p_fea) == pytest.approx((0.5, 1.0))


def test__calculate_tts_seconds__given_the_same_run_time_in_each_solver_unit__returns_the_same_tts() -> None:
    """Metamorphic relation: 3 s of simulated annealing and 3,000,000 us of QPU access give one TTS."""
    # Arrange
    samples = [([1, 0], 1.0, 1), ([0, 1], 3.0, 3)]

    # Act
    seconds = analysis.calculate_tts_seconds(samples, 1, 1.0, "SimulatedAnnealing", {"total_time_seconds": 3.0})
    microseconds = analysis.calculate_tts_seconds(
        samples, 1, 1.0, "QuantumAnnealing", {"qpu_access_time_microseconds": 3_000_000}
    )

    # Assert
    assert microseconds == pytest.approx(seconds)


# =============================================================================
# calculate_feasibility_boundary
# =============================================================================


def test__calculate_feasibility_boundary__given_tables__returns_the_lowest_energy_plus_rho() -> None:
    # Arrange
    tables = [probability_table({3.0: 0.5, 9.0: 0.5}), probability_table({2.0: 1.0})]

    # Act
    boundary = analysis.calculate_feasibility_boundary(rho=4.0, s=2, df_list=tables)

    # Assert
    assert boundary == pytest.approx(6.0)


def test__calculate_feasibility_boundary__given_no_tables__returns_rho_alone() -> None:
    # Act
    boundary = analysis.calculate_feasibility_boundary(rho=4.0, s=2)

    # Assert
    assert boundary == pytest.approx(4.0)


def test__calculate_feasibility_boundary__given_empirical_method__returns_the_middle_of_the_largest_gap() -> None:
    # Arrange: energies 1, 2, 10, 11: the largest gap is 2 -> 10, whose middle is 6.
    tables = [probability_table({1.0: 0.25, 2.0: 0.25, 10.0: 0.25, 11.0: 0.25})]

    # Act
    boundary = analysis.calculate_feasibility_boundary(rho=4.0, s=2, df_list=tables, method="empirical")

    # Assert
    assert boundary == pytest.approx(6.0)


def test__calculate_feasibility_boundary__given_both_methods__returns_both_values() -> None:
    # Arrange
    tables = [probability_table({1.0: 0.25, 2.0: 0.25, 10.0: 0.25, 11.0: 0.25})]

    # Act
    result = analysis.calculate_feasibility_boundary(rho=4.0, s=2, df_list=tables, method="both")

    # Assert
    assert result["theoretical"] == pytest.approx(5.0)
    assert result["empirical"] == pytest.approx(6.0)
    assert result["boundaries_per_solver"] == pytest.approx([6.0])


@pytest.mark.parametrize("method,tables", [("guess", None), ("empirical", None), ("empirical", [])])
def test__calculate_feasibility_boundary__given_an_unusable_request__raises_value_error(method, tables) -> None:
    # Act
    with pytest.raises(Exception) as error:
        analysis.calculate_feasibility_boundary(rho=4.0, s=2, df_list=tables, method=method)

    # Assert
    assert isinstance(error.value, ValueError)


# =============================================================================
# calculate_approximation_ratio
# =============================================================================


@pytest.mark.parametrize(
    "glob_obj,best_obj,expected",
    [
        (100.0, 100.0, 0.0),  # matching the reference gives a gap of zero
        (150.0, 100.0, -0.5),  # the docstring claims 1.5 for this input
        (50.0, 100.0, 0.5),
    ],
)
def test__calculate_approximation_ratio__given_two_objectives__returns_one_minus_their_ratio(
    glob_obj: float, best_obj: float, expected: float
) -> None:
    # Characterization test: pins what the notebook plots as "1 - Approximation Ratio" (cell 14).

    # Act
    result = analysis.calculate_approximation_ratio(glob_obj, best_obj)

    # Assert
    assert result == pytest.approx(expected)


def test__calculate_approximation_ratio__given_a_zero_reference__raises_value_error() -> None:
    # Act
    with pytest.raises(Exception) as error:
        analysis.calculate_approximation_ratio(1.0, 0.0)

    # Assert
    assert isinstance(error.value, ValueError)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True], ids=["nan", "inf", "bool"])
def test__run_time_seconds__given_a_non_finite_or_bool_time__raises_value_error(value) -> None:
    """A NaN or infinite run time would make every TTS NaN or infinite without an error (review of #31)."""
    # Act / Assert
    with pytest.raises(ValueError, match="positive finite"):
        analysis.run_time_seconds("SimulatedAnnealing", {"total_time_seconds": value})


def test__calculate_tts__given_a_negative_num_nodes__raises_value_error() -> None:
    """A negative num_nodes used to drop the last variables of a list but count nothing in a dict."""
    # Arrange
    reads = [([1, 0, 0], 1.0, 1)]

    # Act / Assert
    with pytest.raises(ValueError, match="num_nodes"):
        analysis.calculate_tts(reads, 1, 1.0, 1.0, num_nodes=-1)
