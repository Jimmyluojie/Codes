"""Publication figures for the static-field frustration study."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.ticker import MaxNLocator
import numpy as np

from spin_electric_field import angular_field
from spin_frustration_main import _apply_publication_style
from triangle_field_study import BONDS, EXCHANGE, POPULATIONS, equivalent_sides

COLORS = ("#1f77b4", "#d62728", "#2ca02c")
STYLES = ("-", "--", "-.")
FIELD = r"$E_0$ (V/Å)"
ANGLE = r"Azimuth $\theta$ (degrees)"
ENERGY = r"Global energy frustration $F^{(E)}$"
KAHN = r"Kahn population $P_i=2\langle S_i^z\rangle$"
J_UNIT = r"Exchange (cm$^{-1}$)"
RATIO = r"$J^{\prime}/J$"


def save(fig, path):
    for ax in fig.axes:
        # A singlet's site polarizations can scatter around zero at roundoff scale.
        if ax.name == "rectilinear" and max(abs(v) for v in ax.get_ylim()) < 1e-10:
            ax.set_ylim(-.05, .05)
    for extension in ("pdf", "png"):
        fig.savefig(path.with_suffix("." + extension), dpi=300, bbox_inches="tight")
    plt.close(fig)


def cartesian(xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    _apply_publication_style(ax, major_labelsize=11)
    ax.ticklabel_format(useOffset=False)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    return fig, ax


def theta_label(theta):
    return rf"$\theta={theta:g}^\circ$"


def geometry_figure(cfg, coordinates):
    xy = np.asarray(coordinates)[:, :2] / cfg.length
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained")
    for ax, theta, title in zip(axes, (*cfg.angles, 25.),
                                ("A1", "A2", "B · example azimuth")):
        ax.set_title(title + "   " + theta_label(theta))
        for (i, j), offset in zip(((0, 1), (1, 2), (2, 0)), ((-.15, .02), (0, -.12), (.15, .02))):
            start, end = xy[i], xy[j]
            ax.plot(*np.array([start, end]).T, color=".3", lw=1.5)
            ax.annotate("", start*.38 + end*.62, start*.57 + end*.43,
                        arrowprops=dict(arrowstyle="->", color=".3", lw=1.5))
            label = f"J_{{{i}{j}}}"
            if equivalent_sides(theta):
                label += "=J'" if (i, j) == (1, 2) else "=J"
            ax.text(*((start + end)/2 + offset), f"${label}$", ha="center", va="center")
        ax.scatter(*xy.T, s=90, color=".15", zorder=3)
        for i, offset in enumerate(((0, .09), (-.055, -.065), (.055, -.065))):
            ax.text(*(xy[i] + offset), str(i), ha="center", va="center", weight="bold")
        origin = np.array([-.10, .62])
        for vector, label in [((.19, 0), "$x$"), ((0, .19), "$y$")]:
            ax.annotate("", origin + vector, origin, arrowprops=dict(arrowstyle="->", color=".25"))
            ax.text(*(origin + 1.24*np.array(vector)), label, va="center", ha="center")
        center = np.array([.50, .26])
        direction = angular_field(1., theta)[:2]
        tip = center + .29*direction
        ax.plot([center[0], center[0]+.37], [center[1]]*2, ":", lw=1, color=".4")
        ax.annotate("", tip, center, arrowprops=dict(arrowstyle="-|>", color="#007970", lw=2.5))
        label_xy = center + .15*direction + .06*np.array([-direction[1], direction[0]])
        ax.text(*label_xy, r"$\mathbf{E}$", color="#00665c", ha="center", va="center")
        ax.add_patch(Arc(center, .30, .30, theta1=0, theta2=theta % 360, color="#007970"))
        if theta % 360:
            anchor = center + angular_field(.205, (theta % 360)/2)[:2]
            ax.text(*anchor, r"$\theta$", color="#00665c", fontsize=9, ha="center", va="center")
        ax.set(aspect="equal", xlim=(-.28, 1.28), ylim=(-.19, 1.03))
        ax.axis("off")
    return fig


def alignments(ax, polar=False):
    # Axes of 01, 12 and 20 modulo 180 degrees are 60, 0 and 120.
    angles = np.arange(0, 360 if polar else 361, 30)
    labels = []
    for angle in angles:
        parallel = angle % 60 == 0
        bond = {60: "01", 0: "12", 120: "20"}[(angle if parallel else angle - 90) % 180]
        symbol = r"\parallel" if parallel else r"\perp"
        labels.append(rf"${symbol}\,{bond}$")
    if polar:
        for idx, minor in [(slice(None, None, 2), False), (slice(1, None, 2), True)]:
            ax.set_xticks(np.deg2rad(angles[idx]), minor=minor)
            ax.set_xticklabels([f"{a}°\n{label}" for a, label in zip(angles[idx], labels[idx])],
                               fontsize=9, minor=minor)
        ax.tick_params(axis="x", which="both", pad=10)
        ax.grid(which="minor", axis="x", linestyle=":", alpha=.45)
    else:
        ax.set_xlim(0, 360)
        ax.set_xticks(angles[::2])
        for angle, label in zip(angles, labels):
            ax.text(angle, 1.018, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)
            ax.axvline(angle, color=".85", lw=.65, ls=":" if angle % 60 else "-", zorder=0)
        ax.set_title(ax.get_title(), pad=26)


def plot_channels(ax, x, table, keys, labels):
    for n, (key, label) in enumerate(zip(keys, labels)):
        ax.plot(x, table[key], color=COLORS[n], ls=STYLES[n], lw=1.9, label=label)


def angular_figures(cfg, rotation, output):
    angle = rotation["theta_deg"]
    title = rf"$E_0={cfg.rotation_field:g}$ V/Å"
    pop_title = title + rf",  $T={cfg.temperature:g}$ K"
    site_labels = [rf"$P_{i}$" for i in range(3)]
    for name, keys, labels, ylabel, heading in [
            ("B_kahn", POPULATIONS, site_labels, KAHN, pop_title),
            ("B_energy", ("F_energy",), [ENERGY], ENERGY, title),
            ("B_exchange", EXCHANGE, [rf"$J_{{{b}}}$" for b in BONDS], J_UNIT, title)]:
        fig, ax = cartesian(ANGLE, ylabel, heading)
        plot_channels(ax, angle, rotation, keys, labels)
        alignments(ax)
        if len(keys) > 1:
            ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, -.32))
        save(fig, output / name)

    for name, keys, labels, heading in [("B_energy_polar", ("F_energy",), [ENERGY], ENERGY),
                                        ("B_kahn_polar", POPULATIONS, site_labels, KAHN)]:
        fig, ax = plt.subplots(figsize=(6.3, 6.3), subplot_kw=dict(projection="polar"),
                               layout="constrained")
        plot_channels(ax, np.deg2rad(angle), rotation, keys, labels)
        values = np.array([rotation[key] for key in keys])
        lo, hi = values.min(), values.max()
        if hi-lo < 1e-10:
            lo, hi = lo-.1, hi+.1
        ticks = MaxNLocator(nbins=3).tick_values(lo, hi)
        ax.set_ylim(ticks[0], ticks[-1])
        ax.set_yticks(ticks[1:-1])
        ax.set_yticklabels([f"{tick:g}" for tick in ticks[1:-1]])
        ax.set_rlabel_position(45)
        for label in ax.get_yticklabels():
            label.set_fontsize(9)
            label.set_bbox(dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
        alignments(ax, polar=True)
        detail = pop_title if len(keys) > 1 else title
        ax.set_title(heading + "\n" + detail, fontsize=12, pad=26)
        ax.set_xlabel(f"Radial scale  {ticks[0]:g} (center) to {ticks[-1]:g} (rim)",
                      labelpad=18, fontsize=10)
        if len(keys) > 1:
            ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.24))
        save(fig, output / name)


def amplitude_figures(cfg, strengths, output):
    title = rf"$S={cfg.spin:g}$"
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9.2, 4),
                             layout="constrained")
    for ax, theta, data in zip(axes, cfg.angles, strengths):
        _apply_publication_style(ax, major_labelsize=10)
        plot_channels(ax, data["E_V_A"], data, POPULATIONS, [rf"$P_{i}$" for i in range(3)])
        ax.set(xlabel=FIELD, title=theta_label(theta) + rf",  $T={cfg.temperature:g}$ K")
        ax.axhline(0., color=".5", lw=.65, zorder=0)
        ax.legend(ncol=3, fontsize=9)
    axes[0].set_ylabel(KAHN)
    save(fig, output / "A_kahn")

    for name, ylabel in [("A_energy", ENERGY), ("A_exchange", J_UNIT), ("A_ratio", RATIO)]:
        fig, ax = cartesian(FIELD, ylabel, title)
        for n, (theta, data) in enumerate(zip(cfg.angles, strengths)):
            x, caption = data["E_V_A"], theta_label(theta)
            if name == "A_exchange":
                keys, labels = EXCHANGE, [rf"$J_{{{b}}}$" for b in BONDS]
                if "Jprime_over_J" in data:
                    keys, labels = EXCHANGE[:2], [r"$J=J_{01}=J_{20}$", r"$J'=J_{12}$"]
                for k, (key, label) in enumerate(zip(keys, labels)):
                    ax.plot(x, data[key], color=COLORS[n], ls=STYLES[k], label=f"{caption}, {label}")
            else:
                key = "Jprime_over_J" if name == "A_ratio" else "F_energy"
                if key in data:
                    ax.plot(x, data[key], color=COLORS[n], ls=STYLES[n], label=caption)
        if ax.lines:
            ax.legend(fontsize=10)
            save(fig, output / name)
        else:
            plt.close(fig)


def comparison_figure(cfg, strengths, original, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), sharex=True, layout="constrained")
    for ax, key in zip(axes.flat, (*POPULATIONS, "F_energy")):
        _apply_publication_style(ax, major_labelsize=10)
        ax.plot(original["Jprime_over_J"], original[key], color=".35", lw=2.8,
                label=r"Fixed $J=500$ cm$^{-1}$")
        for n, (theta, data) in enumerate(zip(cfg.angles, strengths)):
            if "Jprime_over_J" in data:
                ax.plot(data["Jprime_over_J"], data[key], color=COLORS[n],
                        ls=("--", ":")[n], lw=2, label=theta_label(theta))
        ax.set_ylabel(ENERGY if key == "F_energy" else rf"Kahn $P_{key[1]}$")
    for ax in axes[1]:
        ax.set_xlabel(RATIO)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(rf"$S={cfg.spin:g}$,  Kahn populations at $T={cfg.temperature:g}$ K")
    save(fig, output / "fixed_J_comparison")


def write_figures(cfg, coordinates, strengths, rotation, original, output):
    with plt.rc_context({"font.size": 11, "axes.labelsize": 12, "pdf.fonttype": 42}):
        save(geometry_figure(cfg, coordinates), output / "triangle_geometry")
        amplitude_figures(cfg, strengths, output)
        angular_figures(cfg, rotation, output)
        if original is not None:
            comparison_figure(cfg, strengths, original, output)
