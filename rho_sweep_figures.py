"""Figures of the rho sweep (issue #35): solution quality and TTS99 against the penalty rho.

Reads the per-run JSON files that rho_sweep.py writes and draws, for each budget type and for the binding and
the unbudgeted sensor count, two figures with one panel column per network. A network without a binding count
(Fossolo, whose unbudgeted count is 1) appears only in the unbudgeted figures.

* ``rho_quality_<budget>_<which>``: the fraction of feasible reads and the gap of the best feasible answer to
  the Gurobi optimum, against rho.
* ``rho_tts_<budget>_<which>``: TTS99 to reach the optimum and to reach within 1% of it, against rho. A run that
  never reaches the target is drawn at its PAR10 time, ten times the time limit.

Each panel marks the critical penalty rho* of its budget (Proposition 15 of the penalty note) and rho = 2 with
vertical lines. Every rho > rho* is exact. At the unbudgeted count rho* = 0. Every figure is written
as PDF and PNG.

Usage:
    python rho_sweep.py --plot
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import rerun_baselines as rb  # noqa: E402
from rho_sweep import PAR_FACTOR  # noqa: E402

# Okabe and Ito's colorblind-safe colors, one fixed color and marker per solver.
STYLE = {
    "SimulatedAnnealing": ("SA", "#E69F00", "o"),
    "TabuSearch": ("Tabu", "#56B4E9", "s"),
    "SimulatedQuantumAnnealing": ("SQA", "#CC79A7", "^"),
    "Gurobi": ("Gurobi", "#000000", "D"),
}
LOG_FLOOR = 1e-5  # seconds; where a time of zero is drawn on a log axis, below every committed time
TEXT = "#333333"
GUIDE = "#8C8C8C"
FIGURES = {
    "quality": (("feasible_fraction", "Feasible fraction", "linear"), ("gap_percent", "Gap to $f^*$ (%)", "symlog")),
    "tts": (("tts99_optimal_par_seconds", "TTS99 to $f^*$ (s)", "log"),
            ("tts99_within_par_seconds", "TTS99 to within 1% (s)", "log")),
}


def load_records(out_dir: Path) -> list[dict]:
    """Return every run record in ``out_dir``, skipping run_settings.json."""
    records = []
    for path in sorted(Path(out_dir).glob("*.json")):
        record = json.loads(path.read_text())
        if "run" in record:
            records.append(record)
    return records


def budget_counts(records: list[dict], city: str, budget: str) -> list[int]:
    """Return the sensor counts swept for one network and budget type, smallest first."""
    return sorted({r["s"] for r in records if r["city"] == city and r["budget"] == budget})


def panel_count(counts: list[int], which: str) -> int | None:
    """Return the sensor count of the binding or the unbudgeted panel, or None for a binding panel of a network
    with only its unbudgeted count."""
    if which == "unbudgeted":
        return counts[-1] if counts else None
    return counts[0] if len(counts) > 1 else None


def series(records: list[dict], city: str, s: int, budget: str, solver: str, field: str) -> tuple[list, list]:
    """Return rho and ``field`` of one network, budget and solver, sorted by rho, skipping missing values."""
    rows = sorted((r["rho"], r.get(field)) for r in records
                  if (r["city"], r["s"], r["budget"], r["solver"]) == (city, s, budget, solver))
    rows = [(rho, value) for rho, value in rows if value is not None and not math.isnan(float(value))]
    return [rho for rho, _ in rows], [float(value) for _, value in rows]


def log_axis_times(times: list) -> list:
    """Return the times to draw on a log axis. A zero time, which the axis would silently drop, moves to
    LOG_FLOOR. Every positive time stays as measured."""
    return [time if time > 0 else LOG_FLOOR for time in times]


def _style_axes() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GUIDE, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5, "savefig.dpi": 300, "pdf.fonttype": 42,
    })


def figure(records: list[dict], kind: str, budget: str, which: str, path_stem: Path) -> list[Path]:
    """Draw one figure and write it as PDF and PNG. Returns the written paths, or none if there is no data."""
    cities = [city for city in rb.NETWORKS if panel_count(budget_counts(records, city, budget), which) is not None]
    if not cities:
        return []
    _style_axes()
    rows = FIGURES[kind]
    fig, axes = plt.subplots(len(rows), len(cities), figsize=(1.45 * len(cities) + 0.6, 3.6), squeeze=False,
                             sharex="col")
    for column, city in enumerate(cities):
        s = panel_count(budget_counts(records, city, budget), which)
        run = [r for r in records if (r["city"], r["s"], r["budget"]) == (city, s, budget)]
        limit = max(r["time_limit_seconds"] for r in run)
        critical = run[0]["critical_rho"]
        for row, (field, label, scale) in enumerate(rows):
            ax = axes[row][column]
            for solver, (name, color, marker) in STYLE.items():
                xs, ys = series(records, city, s, budget, solver, field)
                if scale == "log":
                    ys = log_axis_times(ys)
                if xs and solver == "Gurobi":
                    # Hollow and underneath, so the samplers it ties with (at 1, 0 or PAR10) stay visible.
                    ax.plot(xs, ys, color=color, marker=marker, markersize=4.6, linewidth=1.0, label=name,
                            markerfacecolor="none", markeredgewidth=0.8, zorder=1.5)
                elif xs:
                    ax.plot(xs, ys, color=color, marker=marker, markersize=3.2, linewidth=1.2, label=name,
                            markeredgecolor="white", markeredgewidth=0.4, zorder=2)
            ax.axvline(critical, color=GUIDE, linestyle="--", linewidth=0.8)
            ax.axvline(2.0, color=GUIDE, linestyle=":", linewidth=0.8)
            ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
            if scale == "log":
                ax.set_yscale("log")
                ax.axhline(PAR_FACTOR * limit, color=GUIDE, linestyle="-", linewidth=0.5)
                ax.set_ylim(top=max(ax.get_ylim()[1], 2 * PAR_FACTOR * limit))
            elif scale == "symlog":
                ax.set_yscale("symlog", linthresh=1.0)
                # An all-zero gap would otherwise get an axis of 0 to 0.055 with two ticks.
                ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 1.0))
            else:
                ax.set_ylim(-0.03, 1.03)
            if row == 0:
                ax.set_title(f"{city}, $s={s}$", color=TEXT)
            if column == 0:
                ax.set_ylabel(label)
            if row == len(rows) - 1:
                ax.set_xlabel(r"$\rho$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    for column in range(1, len(cities)):
        for handle, name in zip(*axes[0][column].get_legend_handles_labels()):
            if name not in labels:
                handles.append(handle)
                labels.append(name)
    from matplotlib.lines import Line2D

    handles += [Line2D([], [], color=GUIDE, linestyle="--", linewidth=0.8),
                Line2D([], [], color=GUIDE, linestyle=":", linewidth=0.8)]
    labels += [r"critical $\rho^\star$", r"$\rho = 2$"]
    if kind == "tts":
        handles.append(Line2D([], [], color=GUIDE, linestyle="-", linewidth=0.5))
        labels.append("not reached (PAR10)")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    written = []
    for suffix in (".pdf", ".png"):
        path = path_stem.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


def make_figures(out_dir: Path) -> list[Path]:
    """Draw every figure from the run records in ``out_dir`` into ``out_dir/figures``."""
    out_dir = Path(out_dir)
    records = load_records(out_dir)
    target = out_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for kind in FIGURES:
        for budget in ("equality", "inequality"):
            for which in ("binding", "unbudgeted"):
                written += figure(records, kind, budget, which, target / f"rho_{kind}_{budget}_{which}")
    return written
