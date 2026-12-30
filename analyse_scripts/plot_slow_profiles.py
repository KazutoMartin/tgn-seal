"""Rebuild Figure 6 from training data and fitted rates. Run from the repository root
with python -m analyse_scripts.plot_slow_profiles.
"""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from analyse_scripts import hawkes_analysis as h


def profile(i):
    name = f"email-Eu-core-temporal-Dept{i}" if i else "CollegeMsg"
    filename = f"summary_new_dept{i}.json" if i else "summary.json"
    data = json.loads((Path("hawkes_results") / name / filename).read_text())
    src, dst, ts = h.load_events(name, "train")
    streams, _ = h.node_streams(src, dst, ts, 30, True)
    assert data["split"] == "train" and len(ts) == data["n_events"]
    assert len(streams) == data["n_nodes_fitted"]
    end = float(ts.max())
    weekly = h.WeeklyProfile(ts)
    nodes = h.build_node_data(streams, end, weekly)
    seasonal = data["three_scale"]
    curves = []
    for window in (0, 30, 90):
        if window * 86400 >= end - ts.min():
            continue
        fit = seasonal["drift"][str(window)] if window else seasonal
        if window:
            h.add_drift_windows(nodes, end, weekly, float(ts.min()), window * 86400.)
        fitter = h.fit_hawkes_drift if window else h.fit_hawkes
        fast = [fit["beta_fast"], fit["beta_medium"]]
        fixed = {k: [h.excitation_sums(d["t"], b) for b in fast] for k, d in nodes.items()}
        # Use the same conditional likelihood as slow_ci in hawkes_analysis.
        grid = np.unique(np.r_[np.geomspace(.25, 60., 28)*86400,
                               fit["half_life_slow_s"], fit["half_life_slow_ci95_s"]])
        grid = grid[np.isfinite(grid) & (grid >= 21600) & (grid <= 60*86400)]
        scores = []
        for half in grid:
            b = h.LN2 / half
            scores.append(sum(fitter(d, fixed[k]+[h.excitation_sums(d["t"], b)],
                                     fast+[b], end)[0] for k, d in nodes.items()))
        print(name, window, "peak (days)", grid[np.argmax(scores)]/86400,
              "range", np.ptp(scores), flush=True)
        curves.append((grid/86400, np.asarray(scores)-max(scores)))
    return curves, seasonal["half_life_slow_s"]/86400, np.array(seasonal["half_life_slow_ci95_s"])/86400


def plot(results):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                         "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 5, figsize=(8.5, 2.45))
    fig.subplots_adjust(left=.071, right=.992, top=.78, bottom=.36, wspace=.44)
    styles = [("#1261ba", "-", "Seasonal baseline"),
              ("#d85c0b", "--", "Drifting baseline (30 d)"),
              ("#008564", ":", "Drifting baseline (90 d)")]
    for ax, i, (curves, peak, interval), step in zip(
            axes, [1, 2, 3, 4, 0], results, [125, 100, 20, 50, 400]):
        title = f"Email Dept {i}" if i else "CollegeMsg"
        ax.set_title(title, fontsize=9.5, pad=15)
        label = f"{peak:.2f} d" if i else f"{24*peak:.2f} h"
        ax.text(.5, 1.045, label, ha="center", transform=ax.transAxes, color=styles[0][0])
        ax.set_xscale("log")
        ax.set_xlim(.25, 60)
        ax.set_xticks([.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(-np.arange(4)*step)
        ax.set_ylim(-4*step, .32*step)
        ax.tick_params(length=2, pad=2, labelsize=7.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#888888")
        ax.grid(axis="y", color="#e2e2e2", linewidth=.5)
        band = ax.axvspan(*interval, color="#dceafa", lw=0, label="95% CI (seasonal)")
        ax.axhline(-1.92, color="#555555", ls=":", lw=.75)
        emp = ax.axvline(-np.log(2)/np.log(.9), color="#333333", ls="--", lw=.9,
                         label=r"Empirical decay ($\lambda=0.9$)")
        cal = ax.axvline(-np.log(2)/np.log(.55 if i else .25), color="#8525a6",
                         ls="-.", lw=1, label="Hawkes-derived decay")
        for (x, y), (color, style, name) in zip(curves, styles):
            ax.plot(x, y, color=color, ls=style, lw=1.5, label=name)
    axes[0].set_ylabel(r"$\ell-\ell_{\max}$")
    fig.text(.53, .195, "Slow half-life (days)", ha="center", fontsize=8.5)
    fig.legend(handles=axes[0].lines[-3:]+[band, emp, cal], loc="lower center",
               ncol=3, frameon=False, borderaxespad=0, columnspacing=2, labelspacing=.3)
    fig.savefig("hawkes_slow_component.pdf", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        plot(list(pool.map(profile, [1, 2, 3, 4, 0])))
