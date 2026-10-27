import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from matplotlib.ticker import PercentFormatter
from wireless.csi_prediction.config import mae_fields, acc_fields
from wireless.csi_prediction.transformers.modules.data import read_results

sns.set_style({
    "axes.edgecolor": "0.2",
    "axes.linewidth": "1.0",
    "grid.color": "0.4",
    "grid.linestyle": ":",
})

plt.rcParams.update({
    "axes.grid": True,
    "axes.axisbelow": True,
    "font.family": "serif",
    "grid.alpha": "0.95",
    "grid.linewidth": "0.5",
    "axes.linewidth": "1.2",
    "xtick.color": "w",
    "ytick.color": "w",
    "xtick.labelcolor": "k",
    "ytick.labelcolor": "k",
})

plt.rcParams['text.color']        = 'black'
plt.rcParams['axes.labelcolor']   = 'black'
plt.rcParams['axes.titlecolor']   = 'black'
plt.rcParams['xtick.color']       = 'white'
plt.rcParams['ytick.color']       = 'white'
plt.rcParams['legend.labelcolor'] = 'black'
plt.rcParams['figure.facecolor']  = 'white'
plt.rcParams['axes.facecolor']    = 'white'

palette = ["#0d1b2a", "#1b263b", "#415a77", "#778da9", "#bfcad9"] #e0e1dd


def ax_mae_bs(ax: plt.Axes) -> str:
    df_bs = read_results(models=[f"BS{n}" for n in range(1, 6)], split="tst")
    df_mae_melt = df_bs[mae_fields+["model"]].melt(id_vars="model", var_name="mae", value_name="percentage")
    df_mae_melt["percentage"] *= 100

    sns.barplot(
        ax=ax, data=df_mae_melt, x="model", y="percentage", hue="mae",
        capsize=0.1, err_kws={"linewidth": 0.7, "color": "k"}, palette=palette[:4],
        edgecolor="w", linewidth=1.0,
    )

    ax.set_box_aspect(1)
    ax.set_ylim(0, 4.0)
    ax.set_xlabel("(a) Base Station", fontsize=11,)
    ax.set_ylabel("Normalized MAE [%]", fontsize=12,)
    ax.set_title("NMAE vs. Base Stations", y=1.00, fontsize=11)  # BS$_{1}$-BS$_{5}$ (2.4 M)
    ax.set_xticks(ax.get_xticks(), [f"BS$_{int(n)}$" for n in range(1, 6)])
    ax.tick_params(axis="both", labelsize=10)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))

    handles, _ = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles=handles,
        labels=["RI", "CQI$_{1}$", "CQI$_{2}$", "PMI"],
        loc="upper right",
        frameon=True,
        ncol=1,
        fontsize=7,
    )
    frame = legend.get_frame()
    frame.set_color("w")
    frame.set_edgecolor("none")
    frame.set_alpha(0.2)
    return "bs"


def ax_mae_size(ax: plt.Axes) -> str:
    models = ["BS1"] + [f"BS1_{n}Blocks" for n in range(2, 7)]
    params = [2.4, 4.2, 6.0, 7.8, 9.5, 11.3]
    df_blocks = read_results(models=models, split="tst")
    df_blocks["params"] = df_blocks["model"].map(dict(zip(models, params)))
    df_blocks = df_blocks[mae_fields+["params"]]
    df_blocks_melt = df_blocks.melt(id_vars="params", var_name="mae", value_name="percentage")
    df_blocks_melt["percentage"] *= 100

    markers = {
        "mae_ri": "v",
        "mae_cqi1": "p",
        "mae_cqi2": "d",
        "mae_pmi": "^",
    }
    sns.lineplot(
        ax=ax, data=df_blocks_melt, x="params", y="percentage", hue="mae",
        palette=palette[:4], linewidth=2.0, markers=markers, style="mae", ms=6, dashes=False,
    )

    ax.set_box_aspect(1)
    ax.set_title("NMAE vs. Model Size (BS$_{1}$)", y=1.00, fontsize=11)
    ax.set_xlabel("(b) Model Parameters [M]", fontsize=11, labelpad=6)
    ax.set_xticks(params)
    ax.tick_params(axis="both", labelsize=10)

    handles, _ = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles=handles,
        labels=["RI", "CQI$_{1}$", "CQI$_{2}$", "PMI"],
        frameon=True,
        loc = "upper right",
        ncol=1,
        fontsize=7,
    )
    frame = legend.get_frame()
    frame.set_color("w")
    frame.set_edgecolor("none")
    frame.set_alpha(0.2)
    return "size"


def ax_mae_power(ax: plt.Axes) -> str:
    mean = pd.read_csv("./results/pdct/bs_nmae_by_power/mean1.csv", usecols=mae_fields).to_numpy()
    std  = pd.read_csv("./results/pdct/bs_nmae_by_power/std1.csv", usecols=mae_fields).to_numpy()
    power_levels = list(range(1, 11))

    markers = ["v", "p", "d", "^"]
    labels = ["RI", "CQI$_{1}$", "CQI$_{2}$", "PMI"]

    for k in range(4):
        ax.plot(
            power_levels,
            mean[:, k],
            marker=markers[k],
            linewidth=1.8,
            markersize=5.5,
            color=palette[k],
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=labels[k],
        )

        ax.fill_between(
            power_levels,
            mean[:, k] - std[:, k],
            mean[:, k] + std[:, k],
            color=palette[k],
            alpha=0.25,
            linewidth=0,
        )

    ax.set_box_aspect(1)
    ax.set_title("NMAE vs. Target Power", y=1.00, fontsize=11) # P$_{\mathrm{tgt}}$ (BS$_{1}$, 2.4M)
    ax.set_xlabel("(b) Target Power [W]", fontsize=11, labelpad=6)
    ax.set_xticks(power_levels)
    ax.tick_params(axis="both", labelsize=10)

    legend = ax.legend(
        loc="upper right",
        frameon=True,
        ncol=1,
        fontsize=7,
    )
    frame = legend.get_frame()
    frame.set_color("w")
    frame.set_edgecolor("none")
    frame.set_alpha(0.2)
    return "power"


def ax_mae_holdout(ax: plt.Axes) -> str:
    bs_number = 2
    models = [
        f"BS{bs_number}_holdout_pl1", f"BS{bs_number}_holdout_pl2", f"BS{bs_number}_holdout_pl3", f"BS{bs_number}_holdout_pl4", f"BS{bs_number}_holdout_pl5",
        f"BS{bs_number}_holdout_pl6", f"BS{bs_number}_holdout_pl7", f"BS{bs_number}_holdout_pl8", f"BS{bs_number}_holdout_pl9", f"BS{bs_number}_holdout_pl10",
    ]
    mean = np.empty((10, 4), dtype=float)
    std  = np.empty((10, 4), dtype=float)

    field_idx = [0, 1, 2, 5]
    for i, name in enumerate(models):
        df_u = pd.read_csv(f"./results/pdct/{name}/mean{bs_number}.csv", index_col=0)
        df_s = pd.read_csv(f"./results/pdct/{name}/std{bs_number}.csv",  index_col=0)
        mean[i, :] = df_u.values[i, field_idx]
        std[ i, :] = df_s.values[i, field_idx]
    
    power_levels = list(range(1, 11))

    markers = ["v", "p", "d", "^"]
    labels = ["RI", "CQI$_{1}$", "CQI$_{2}$", "PMI"]

    for k in range(4):
        ax.plot(
            power_levels,
            mean[:, k],
            marker=markers[k],
            linewidth=1.8,
            markersize=5.5,
            color=palette[k],
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=labels[k],
        )

        ax.fill_between(
            power_levels,
            mean[:, k] - std[:, k],
            mean[:, k] + std[:, k],
            color=palette[k],
            alpha=0.25,
            linewidth=0,
        )

    ax.set_box_aspect(1)
    ax.set_ylim(-1.5, 31.5)
    ax.set_ylabel("Normalized MAE [%]", fontsize=12,)
    ax.set_title("NMAE vs. Holdout Power", y=1.00, fontsize=11) # P$_{\mathrm{tgt}}$ (BS$_{1}$, 2.4M)
    ax.set_xlabel("(a) Holdout Power [W]", fontsize=11, labelpad=6)
    ax.set_xticks(power_levels)
    ax.tick_params(axis="both", labelsize=10)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))

    legend = ax.legend(
        loc="upper right",
        frameon=True,
        ncol=1,
        fontsize=7,
    )
    frame = legend.get_frame()
    frame.set_color("w")
    frame.set_edgecolor("none")
    frame.set_alpha(0.2)
    return "holdout"


def plot_mae_combined(show=True, save=False):
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(6,3), sharey=True)
    plt.subplots_adjust(wspace=0.22)
    name1 = ax_mae_holdout(ax1)
    # name1 = ax_mae_bs(ax1)
    name2 = ax_mae_power(ax2)
    # name2 = ax_mae_size(ax2)

    print(f"plotting : nmae_{name1}_and_{name2}")

    if save == True:
        plt.tight_layout()
        plt.savefig(f"./figs/nmae_{name1}_and_{name2}.pdf", format="pdf")
    if show == True:
        plt.tight_layout()
        plt.show()


def main():
    plot_mae_combined(show=True, save=True)


if __name__=="__main__":
    main()





# fields = ["ri", "cqi1", "cqi2", "i11", "i13"]
# acc = [f"acc_{f}" for f in fields]

# # sns.set_style("whitegrid", {
# #     # "grid.width": "10",
# #     "grid.color": ".92",
# # })
# fig, axes = plt.subplots(2, 3, figsize=(8,4), sharex=True, sharey=True)
# axes
# ax1: plt.Axes = axes[0][0]
# ax2: plt.Axes = axes[0][1]
# ax3: plt.Axes = axes[0][2]
# ax4: plt.Axes = axes[1][0]
# ax5: plt.Axes = axes[1][1]
# ax6: plt.Axes = axes[1][2]

# ax.plot([argmax_bs1, argmax_bs1], [0, max_bs1], c="k", lw=0.7, ls="--", alpha=0.5)
# ax.plot([argmax_bs2, argmax_bs2], [0, max_bs2], c="k", lw=0.7, ls="--", alpha=0.5)
# ax.plot([argmax_bs3, argmax_bs3], [0, max_bs3], c="k", lw=0.7, ls="--", alpha=0.5)
# ax.plot([argmax_bs4, argmax_bs4], [0, max_bs4], c="k", lw=0.7, ls="--", alpha=0.5)
# ax.plot([argmax_bs5, argmax_bs5], [0, max_bs5], c="k", lw=0.7, ls="--", alpha=0.5)

# sns.lineplot(ax=ax, data=df_val_bs1, x="epoch", y=acc, lw=2.5, color=palette[0], ls="-",  label="BS1")
# sns.lineplot(ax=ax, data=df_val_bs2, x="epoch", y=acc, lw=2.5, color=palette[1], ls=":", label="BS2")
# sns.lineplot(ax=ax, data=df_val_bs3, x="epoch", y=acc, lw=2.5, color=palette[2], ls="--", label="BS3")
# sns.lineplot(ax=ax, data=df_val_bs4, x="epoch", y=acc, lw=2.5, color=palette[3], ls="-.",  label="BS4")
# sns.lineplot(ax=ax, data=df_val_bs5, x="epoch", y=acc, lw=2.5, color=palette[4], ls="-",  label="BS5")

# ax.plot(argmax_bs1, max_bs1, marker="D", ms=8,   c=palette[0], markeredgecolor="k", markeredgewidth=1)
# ax.plot(argmax_bs2, max_bs2, marker="P", ms=9.5, c=palette[1], markeredgecolor="k", markeredgewidth=1)
# ax.plot(argmax_bs3, max_bs3, marker="^", ms=9,   c=palette[2], markeredgecolor="k", markeredgewidth=1)
# ax.plot(argmax_bs4, max_bs4, marker="s", ms=8.5, c=palette[3], markeredgecolor="k", markeredgewidth=1)
# ax.plot(argmax_bs5, max_bs5, marker="o", ms=9,   c=palette[4], markeredgecolor="k", markeredgewidth=1)

# ax.text(argmax_bs1, max_bs1+0.12, f"{max_bs1:.2f}", color="k", fontfamily="arial", fontsize=14, ha="center", va="center")
# ax.text(argmax_bs2, max_bs2+0.09, f"{max_bs2:.2f}", color="k", fontfamily="arial", fontsize=14, ha="center", va="center")
# ax.text(argmax_bs3, max_bs3-0.16, f"{max_bs3:.2f}", color="k", fontfamily="arial", fontsize=14, ha="center", va="center")
# ax.text(argmax_bs4, max_bs4+0.08, f"{max_bs4:.2f}", color="k", fontfamily="arial", fontsize=14, ha="center", va="center")
# ax.text(argmax_bs5, max_bs5+0.09, f"{max_bs5:.2f}", color="k", fontfamily="arial", fontsize=14, ha="center", va="center")

# plt.ylabel(fontfamily="serif", fontsize=16, ylabel=f"Validation Accuracy [%] - {field.upper()}",)
# plt.xlabel(fontfamily="serif", fontsize=16, xlabel="Epoch")
# plt.xticks(fontsize=14)
# plt.yticks(fontsize=14)
# ax.yaxis.get_offset_text().set_fontsize(14)

# fig.tight_layout()
# plt.legend(
#     loc="upper center",
#     bbox_to_anchor=(0.5, 1.125),
#     ncol=5,
#     columnspacing=3,
#     frameon=False,
#     prop={"family": "serif", "size": 12}
# )
# for label in ax.get_xticklabels() + ax.get_yticklabels():
#     label.set_fontfamily('arial')

# ax.yaxis.set_major_locator(MaxNLocator(nbins=3))

# plt.ylim(97.5, 99.0)
# # plt.show()

# plt.savefig("ri_acc1.pdf", format="pdf", bbox_inches="tight")


