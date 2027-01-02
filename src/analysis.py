"""Turning sampler output into tables and metrics: energy/probability tables, energy binning,
time to solution (TTS), the feasibility boundary and the approximation gap.
"""

import math
import operator

import numpy as np
import pandas as pd

# Where each solver's run time is in the timing record saved with a run (the "timing" field of its JSON
# log, written by notebook cells 27, 29, 36 and 40), and how many seconds one unit of it is. Simulated
# annealing, tabu search and simulated quantum annealing (OpenJij) are timed with time.time() around the
# sample call, in seconds. D-Wave reports the Leap hybrid run_time and the quantum annealer's QPU access
# time in microseconds.
RUN_TIME_FIELDS = {
    "SimulatedAnnealing": ("total_time_seconds", 1.0),
    "TabuSearch": ("total_time_seconds", 1.0),
    "SimulatedQuantumAnnealing": ("total_time_seconds", 1.0),
    "LeapHybrid": ("run_time_microseconds", 1e-6),
    "QuantumAnnealing": ("qpu_access_time_microseconds", 1e-6),
}


def samples_to_df(samples):
    """
    Convert samples list (from JSON) to a DataFrame suitable for plotting.
    
    Parameters
    ----------
    samples : list of dict
        List of sample dictionaries, each containing:
        - 'energy': float
        - 'num_occurrences': int
    
    Returns
    -------
    pd.DataFrame
        DataFrame with energy as index and probability as column.
    
    Example
    -------
    >>> data = load_samples_from_json('logs/Fossolo/Fossolo_SimulatedAnnealing.json')
    >>> df = samples_to_df(data['samples'])
    >>> print(df.head())
    """
    # Aggregate energies and their occurrences
    energy_counts = {}
    total_occurrences = 0
    
    for sample in samples:
        energy = sample['energy']
        num_occ = sample['num_occurrences']
        
        if energy in energy_counts:
            energy_counts[energy] += num_occ
        else:
            energy_counts[energy] = num_occ
        
        total_occurrences += num_occ
    
    # Convert to probabilities
    energy_probs = {energy: count / total_occurrences for energy, count in energy_counts.items()}
    
    # Create DataFrame
    df = pd.DataFrame.from_dict(energy_probs, orient='index', columns=['Probability']).sort_index()
    df.index.name = 'Energy'
    return df


def sampleset_to_df(results, skip=1, imported=False):
    """
    Convert the results of the optimization to a dataframe.
    Parameters
    ----------
    results : dimod.SampleSet or similar
        The results of the optimization.
    skip : int, optional
        parameter to avoid putting all xlabels, by default 1
    imported : bool, optional
        If True, expects results as a dict-like with 'energy' and 'num_occurrences'.
    Returns
    -------
    pd.DataFrame
        DataFrame with energy as index and probability as column.
    """
    if imported:
        energies = results['energy']
        occurrences = results['num_occurrences']
    else:
        energies = results.data_vectors['energy']
        occurrences = results.data_vectors['num_occurrences']
    counts = {}
    total = sum(occurrences)
    for index, energy in enumerate(energies):
        if energy in counts:
            counts[energy] += occurrences[index]
        else:
            counts[energy] = occurrences[index]
    for key in counts:
        counts[key] /= total
    df = pd.DataFrame.from_dict(counts, orient='index').sort_index()
    df.columns = ['Probability']
    df.index.name = 'Energy'
    return df


def sum_infeas_soln(df, threshold):
    """
    Consolidate the infeasible solutions in the results dataframe.
    Parameters
    ----------
    df : pd.DataFrame
        The results of the optimization.
    threshold : float
        The energy threshold for the optimal or feasible solution.
    Returns
    -------
    pd.DataFrame
        DataFrame with infeasible solutions summed and appended as a new row.
    """
    infeasible = df[df.index > threshold]
    infeasible_sum = infeasible.sum()
    infeasible_sum.name = threshold
    df = df[df.index <= threshold]
    df = pd.concat([df, infeasible_sum.to_frame().T])
    return df


def bin_energy_levels(df, bin_size=0.1, round_decimals=2):
    """
    Bin the energy levels of a dataframe to reduce clutter.
    Parameters
    ----------
    df : pd.DataFrame
        The dataframe with energy levels as index and probabilities as values.
    bin_size : float
        The size of each bin.
    round_decimals : int
        The number of decimal places to round the energy levels to.
    Returns
    -------
    pd.DataFrame
        A dataframe with binned energy levels.
    """
    binned_index = (df.index.to_series() // bin_size * bin_size).round(round_decimals)
    binned_df = df.copy()
    binned_df.index = binned_index
    binned_df = binned_df.groupby(binned_df.index).sum()
    return binned_df


def _sensor_count(sample, num_nodes=None):
    """Returns the number of sensors one sample places: the sum of its sensor variables.

    sample is dict-like (a dict or a dimod sample, keyed by variable label) or a sequence (a NumPy array,
    list or tuple, in variable order). With num_nodes, only the variables 0 to num_nodes - 1 count, which
    leaves out the slack bits that build_Q_matrix(..., budget="inequality") places after the nodes; the
    labels of a dict-like sample must then be integers or integer strings, as in dimod and JSON samples.
    The count is a Python int. dimod stores sample values as int8, and summing those without a cast wraps
    around at 128 sensors.
    """
    if num_nodes is not None:
        num_nodes = operator.index(num_nodes)
        if num_nodes < 0:
            raise ValueError(f"num_nodes must be nonnegative, got {num_nodes}")
    if hasattr(sample, "items"):
        if num_nodes is None:
            return sum(int(value) for value in sample.values())
        return sum(int(value) for label, value in sample.items() if 0 <= int(label) < num_nodes)
    values = np.asarray(sample).ravel()
    return int(values.sum() if num_nodes is None else values[:num_nodes].sum())


def tts_99(single_run_time, p):
    """
    Return the time to solution at 99% confidence, TTS = t * max(1, log(1 - 0.99) / log(1 - p)).

    At least one run is always needed, so the repetition count is never below 1. Without that floor
    the formula would give less than one run whenever p > 0.99.

    Parameters
    ----------
    single_run_time : float
        The time t of one run, that is one read (anneal, tabu restart or hybrid call), in any unit.
    p : float
        The probability that one run succeeds, between 0 and 1.

    Returns
    -------
    float
        The TTS, in the unit of single_run_time: t when p >= 0.99, infinity when p = 0.

    Raises
    ------
    ValueError
        If single_run_time is not positive and finite, or p is NaN.
    """
    if not (math.isfinite(single_run_time) and single_run_time > 0):
        raise ValueError(f"single_run_time must be positive and finite, not {single_run_time}")
    if math.isnan(p):
        raise ValueError("p is NaN")
    if p >= 0.99:
        return float(single_run_time)
    if p <= 0:
        return np.inf
    # log1p keeps log(1 - p) nonzero for p far below 1e-16, where 1 - p rounds to 1.
    return float(single_run_time * math.log(0.01) / math.log1p(-p))


def calculate_tts(sample_set, s, energy_threshold, exec_time, budget="equality", num_nodes=None):
    """
    Calculate the time to solution (optimality or feasibility) for the simulated annealing solver.
    Parameters
    ----------
    sample_set : dimod.SampleSet or iterable
        The samples returned by the simulated or quantum annealing solver, or an iterable of
        (sample, energy, num_occurrences) where each sample is dict-like (a dict or dimod sample) or a
        NumPy array, list or tuple of 0/1 values in variable order.
    s : int
        The expected total size for feasible solutions.
    energy_threshold : float
        The energy threshold for the optimal solution. A read counts as optimal only if it is also
        feasible, since an infeasible read can tie the optimal energy when the penalty is small.
    exec_time : float
        The run time of the whole sample set, all reads together. One run of the TTS formula is one read,
        so the TTS uses exec_time divided by the number of reads (issue #13: before, it used the time of
        all reads, which made every TTS too large by the number of reads). The TTS values are in the
        unit of exec_time; calculate_tts_seconds converts each solver's timing record to seconds first.
    budget : str, optional
        "equality" (default) counts a read as feasible when it places exactly s sensors, "inequality"
        when it places at most s.
    num_nodes : int, optional
        Count only the first num_nodes variables as sensors, leaving out the slack bits of the inequality
        QUBO. Default None counts every variable. Pass num_nodes=len(G) for raw samples of the inequality
        QUBO: without it the slack bits count as sensors and p_fea and p_opt come out too low.
    Returns
    -------
    tuple
        (TTS_opt, TTS_fea, p_opt, p_fea)
    """
    if budget not in ("equality", "inequality"):
        raise ValueError(f"budget must be 'equality' or 'inequality', got {budget!r}")
    if hasattr(sample_set, 'data'):
        samples_data = list(sample_set.data(['sample', 'energy', 'num_occurrences']))
    else:
        samples_data = list(sample_set)
    p_opt = 0
    p_fea = 0
    n = 0
    for sample, energy, num_ocu in samples_data:
        sensors = _sensor_count(sample, num_nodes)
        feasible = (sensors == s) if budget == "equality" else (sensors <= s)
        if feasible:
            p_fea += num_ocu
        if feasible and energy <= energy_threshold:
            p_opt += num_ocu
        n += num_ocu
    p_opt = p_opt/n if n else 0
    p_fea = p_fea/n if n else 0
    single_run_time = exec_time / n if n else exec_time
    TTS_opt = tts_99(single_run_time, p_opt)
    TTS_fea = tts_99(single_run_time, p_fea)
    print(f'Probability of optimal solution <= {energy_threshold} : {p_opt}')
    print(f'Probability of feasible solution satisfying constraints : {p_fea}')
    print(f'Time to solution for optimal solution : {TTS_opt}')
    print(f'Time to solution for feasible solution : {TTS_fea}')
    return TTS_opt, TTS_fea, p_opt, p_fea


def run_time_seconds(solver_name, timing):
    """
    Return the run time, in seconds, that the time to solution of one solver run is based on.

    This is the only place where solver time units are converted (see RUN_TIME_FIELDS): wall-clock
    seconds for simulated annealing, tabu search and simulated quantum annealing, the run_time of the
    Leap hybrid solver and the QPU access time of quantum annealing, both reported by D-Wave in
    microseconds.

    Parameters
    ----------
    solver_name : str
        'SimulatedAnnealing', 'TabuSearch', 'SimulatedQuantumAnnealing', 'LeapHybrid' or 'QuantumAnnealing',
        as in the log file names.
    timing : dict
        The timing record saved with the run, e.g. {'total_time_seconds': 1.76} or
        {'run_time_microseconds': 2995764, 'run_time_seconds': 2.995764}.

    Returns
    -------
    float
        The run time in seconds.

    Raises
    ------
    ValueError
        If solver_name is not one of the five solvers above.
    KeyError
        If the timing record does not hold the field this solver's time is read from.
    ValueError
        If that field is empty, zero, negative, infinite, NaN or a bool, as when D-Wave did not report a
        run time.
    """
    if solver_name not in RUN_TIME_FIELDS:
        raise ValueError(f"unknown solver {solver_name!r}; expected one of {sorted(RUN_TIME_FIELDS)}")
    field, seconds_per_unit = RUN_TIME_FIELDS[solver_name]
    if field not in timing:
        raise KeyError(f"the timing record of {solver_name} has no {field!r} field (it has {sorted(timing)})")
    value = timing[field]
    seconds = None if value is None or isinstance(value, bool) else float(value)
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"the timing record of {solver_name} has no positive finite {field!r}: {value!r}")
    return seconds * seconds_per_unit


def calculate_tts_seconds(sample_set, s, energy_threshold, solver_name, timing, budget="equality", num_nodes=None):
    """
    Calculate the time to solution in seconds from a solver's samples and the timing record of its run.

    This is calculate_tts with exec_time = run_time_seconds(solver_name, timing), so the TTS of every
    solver is in seconds whatever unit the solver reports its time in.

    Returns
    -------
    tuple
        (TTS_opt, TTS_fea, p_opt, p_fea), with both times in seconds.

    Example
    -------
    >>> calculate_tts_seconds(sampleset_Leap, s, threshold, 'LeapHybrid', leap_results['timing'])
    """
    exec_time = run_time_seconds(solver_name, timing)
    return calculate_tts(sample_set, s, energy_threshold, exec_time, budget=budget, num_nodes=num_nodes)


def calculate_feasibility_boundary(rho, s, df_list=None, method='theoretical'):
    """
    Calculate the feasibility boundary that separates feasible from infeasible solutions.
    
    In QUBO formulation:
    - Energy = objective_value + penalty_term
    - Penalty term = rho*(sum(x_i) - s)^2
    - For feasible solutions (sum(x_i) = s): penalty = 0
    - For 1 sensor deviation: penalty = rho
    
    Therefore, feasibility boundary = min_feasible_energy + rho
    
    The boundary is a reference line, not a feasibility test. It separates feasible from infeasible reads
    only when rho exceeds the spread of the sampled feasible energies. At rho = 2, which is exact, a
    feasible read on ZJ or Modena can sit above it and an infeasible read below it. To label reads, count
    their sensors instead.
    
    Parameters
    ----------
    rho : float
        The penalty parameter from QUBO formulation.
    s : int
        The target number of sensors.
    df_list : list of pd.DataFrame, optional
        List of dataframes with energy levels as index for empirical method.
    method : str, optional
        Method to calculate boundary: 'theoretical', 'empirical', or 'both'.
        Default is 'theoretical'.
    
    Returns
    -------
    float or dict
        The feasibility boundary energy value. If method='both', returns dict with
        {'theoretical': value, 'empirical': value, 'boundaries_per_solver': list}.
    
    Notes
    -----
    - Theoretical: boundary = min_energy + rho (minimum penalty for 1 sensor deviation)
    - Empirical: finds largest energy gap in the data distribution (may not be accurate)
    """
    if method == 'theoretical' or method == 'both':
        # Theoretical boundary: minimum energy where penalty starts (deviation by 1)
        if df_list is not None and len(df_list) > 0:
            min_energy = min([df.index.min() for df in df_list if len(df) > 0])
            theoretical_boundary = min_energy + rho
        else:
            # Fallback: return just rho as relative boundary
            theoretical_boundary = rho
    
    if method == 'empirical' or method == 'both':
        if df_list is None or len(df_list) == 0:
            raise ValueError("df_list must be provided for empirical method")
        
        empirical_boundaries = []
        for df in df_list:
            if len(df) > 1:
                energies = sorted(df.index)
                gaps = [energies[i+1] - energies[i] for i in range(len(energies)-1)]
                max_gap_idx = gaps.index(max(gaps))
                # Boundary is in the middle of the largest gap
                boundary = (energies[max_gap_idx] + energies[max_gap_idx + 1]) / 2
                empirical_boundaries.append(boundary)
        
        empirical_boundary = np.mean(empirical_boundaries) if empirical_boundaries else None
    
    if method == 'theoretical':
        return theoretical_boundary
    elif method == 'empirical':
        return empirical_boundary
    elif method == 'both':
        result = {
            'theoretical': theoretical_boundary,
            'empirical': empirical_boundary,
            'boundaries_per_solver': empirical_boundaries if 'empirical_boundaries' in locals() else []
        }
        return result
    else:
        raise ValueError("method must be 'theoretical', 'empirical', or 'both'")


def calculate_approximation_ratio(glob_Obj, best_Obj):
    """
    Calculates the approximation ratio between the global objective value and the best known objective value.
    Args:
        glob_Obj (float): The global objective value obtained from the optimization.
        best_Obj (float): The best found objective value with a method for comparison.
    Returns:
        float: The approximation ratio, calculated as glob_Obj / best_Obj.
    Raises:
        ValueError: If best_Obj is zero to avoid division by zero.
    Examples:
        >>> ratio = calculate_approximation_ratio(150, 100)
        >>> print(ratio)
        1.5
    """
    if best_Obj == 0:
        raise ValueError("best_Obj cannot be zero to avoid division by zero.")
    return 1 - (glob_Obj / best_Obj)
