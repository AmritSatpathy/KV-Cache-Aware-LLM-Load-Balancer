"""Static scientific figures for the paired simulator study."""

from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..routing import PolicyName
from .analysis import Estimate, StudyAnalysis

_BLUE = "#1d527c"
_TEAL = "#00796b"
_GRAY = "#535d68"


def _intervals(
    axes: Axes, rows: Sequence[tuple[str, Estimate, str]], *, zero_line: bool = True
) -> None:
    axes.set_axisbelow(True)
    axes.grid(axis="x", color="#e1e7ee", linewidth=0.7)
    if zero_line:
        axes.axvline(0, color=_GRAY, linewidth=1, linestyle="--")
    for y, (_, estimate, color) in enumerate(rows):
        axes.hlines(y, estimate.lower_95, estimate.upper_95, color=color, linewidth=1.8)
        axes.scatter(estimate.mean, y, s=28, color=color, zorder=3)
    axes.set_yticks(range(len(rows)), [label for label, _, _ in rows])
    axes.set_ylim(len(rows) - 0.4, -0.6)
    axes.tick_params(axis="y", length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)


def _save_forest(
    path: Path, title: str, xlabel: str, rows: Sequence[tuple[str, Estimate, str]]
) -> None:
    figure = Figure(
        figsize=(8.2, 1.8 + 0.33 * len(rows)), layout="constrained", dpi=160
    )
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    _intervals(axes, rows)
    axes.set_title(title, loc="left", fontsize=12, pad=10)
    axes.set_xlabel(xlabel)
    figure.savefig(path)


def _label(policy: PolicyName) -> str:
    if policy.value.startswith("adaptive-no-"):
        return policy.value.replace("adaptive-no-", "adaptive without ")
    return policy.value.replace("-", " ")


def write_plots(analysis: StudyAnalysis, output: Path) -> None:
    seed_count = len(analysis.evaluation_seeds)
    caption = f"Simulation · {seed_count} paired seeds · 95% bootstrap intervals"
    _save_forest(
        output / "goodput-paired.png",
        f"SLO goodput across core scenarios\n{caption}",
        "Adaptive minus comparator (SLO requests/s)",
        [
            (
                _label(policy),
                estimate,
                _TEAL if policy.value.startswith("adaptive-") else _BLUE,
            )
            for policy, estimate in analysis.pooled_adaptive_minus_policy_rps.items()
        ],
    )
    _save_forest(
        output / "scenario-effects.png",
        f"Adaptive and fixed-weight by scenario\n{caption}",
        "Adaptive minus fixed-weight (SLO requests/s)",
        [
            (
                name.replace("-", " "),
                estimate,
                _BLUE if name in analysis.core_scenarios else _TEAL,
            )
            for name, estimate in analysis.scenario_adaptive_minus_fixed_rps.items()
        ],
    )
    if analysis.per_class_attainment_pct:
        classes = analysis.per_class_attainment_pct
        row_count = len(next(iter(classes.values())))
        figure = Figure(
            figsize=(3.6 * len(classes) + 1.4, 1.9 + 0.33 * row_count),
            layout="constrained",
            dpi=160,
        )
        FigureCanvasAgg(figure)
        panels = figure.subplots(1, len(classes), squeeze=False)[0]
        for index, (name, estimates) in enumerate(classes.items()):
            axes = panels[index]
            _intervals(
                axes,
                [
                    (
                        _label(policy),
                        estimate,
                        _TEAL if policy == PolicyName.ADAPTIVE else _BLUE,
                    )
                    for policy, estimate in estimates.items()
                ],
                zero_line=False,
            )
            axes.set_xlim(0, 100)
            if index > 0:
                axes.tick_params(labelleft=False)
            axes.set_title(name.replace("-", " "), loc="left", fontsize=11)
            axes.set_xlabel("SLO attainment (%)")
        figure.suptitle(f"SLO attainment by request class\n{caption}", fontsize=12)
        figure.savefig(output / "class-attainment.png")
    if analysis.sensitivity:
        _save_forest(
            output / "latency-sensitivity.png",
            f"Change in the goodput contrast under higher latency costs\n{caption}",
            "Change relative to reference (SLO requests/s)",
            [
                (
                    effect.scenario.replace("-", " "),
                    effect.change_in_goodput_delta_rps,
                    _TEAL,
                )
                for effect in analysis.sensitivity
            ],
        )
