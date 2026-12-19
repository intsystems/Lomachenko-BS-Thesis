"""График последнего слайда ВКР."""

import matplotlib.pyplot as plt


def plot_gaps(curves):
    medians = curves.groupby("k")[["dual", "adaptive"]].median()
    with plt.style.context("default"), plt.rc_context(
        {"pdf.fonttype": 42, "font.size": 13}
    ):
        fig, ax = plt.subplots(figsize=(9.4, 4.78), layout="constrained")
        for col, label, mark in [
            ("dual", "Двойственный зазор", "o"),
            ("adaptive", "Адаптивный конусный зазор", "s"),
        ]:
            ax.semilogy(
                medians.index, medians[col], marker=mark, ms=4.8, lw=2.2, label=label
            )
        ax.set_xticks(range(0, 19, 2))
        ax.set_xlim(-0.35, 18.35)
        ax.set_ylim(2e-8, 1.3)
        ax.set_yticks([10 ** (-k) for k in range(8)])
        ax.set_xlabel("Шаг барьерного метода")
        ax.set_ylabel("Медиана относительного зазора")
        ax.grid(True, alpha=0.27)
        ax.legend(loc="lower left", fontsize=12, framealpha=0.97)
        return fig
