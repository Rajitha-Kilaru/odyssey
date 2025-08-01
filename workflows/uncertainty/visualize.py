import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import uncertainty_toolbox as uct
from workflows.uncertainty.utils import get_proportion_lists_vectorized


def uncertainty_plots(
    pred_mean: np.array,
    pred_std: np.array,
    y: np.array,
    plot_save_str: str = "row",
    ylims: tuple = (-np.inf, np.inf),
    xlims: tuple = (-np.inf, np.inf),
    n_subset: int = None,
    title: str = None,
    savefig: bool = True,
    prop_type: str = "quantile",
    num_bins: int = 100,
) -> None:
    """Generate uncertainty plots

    Parameters
    ----------
    pred_mean : np.array
        Array with predicted means.
    pred_std : np.array
        Array with standard deviations.
    y : np.array
        Array with observed (real) values.
    plot_save_str : str, optional
        Save plots as row or column, by default "row"
    ylims : tuple, optional
        Y axis limits, by default (-np.inf, np.inf)
    xlims : tuple, optional
        X axis limits, by default (-np.inf, np.inf)
    n_subset : int, optional
        Size of subset, by default None
    title : str, optional
        Description of figure, by default None
    savefig : bool, optional
        Save figure to file, by default True
    prop_type : str, optional
        The type of proportion, by default "quantile"
    num_bins : int, optional
        Number of bins, by default 100
    """

    # Set plot style
    uct.viz.set_style()
    uct.viz.update_rc("text.usetex", True)  # Set to True for system latex
    uct.viz.update_rc("font.size", 12)  # Set font size
    uct.viz.update_rc("xtick.labelsize", 12)  # Set font size for xaxis tickgg labels
    uct.viz.update_rc("ytick.labelsize", 12)  # Set font size for yaxis tick labels
    fig, axs = plt.subplots(1, 3, figsize=(17, 8))
    # # Make xy plotgg
    # axs[0] = uct.plot_xy(
    #     pred_mean, pred_std, y, x, n_subset=n_subset, ylims=ylims, xlims=xlims, ax=axs[0]
    # )
    axs[0] = uct.plot_xy(pred_mean, pred_std, y, np.arange(len(y)), ax=axs[0])

    # Make ordered intervals plot
    axs[1] = uct.plot_intervals_ordered(
        pred_mean,
        pred_std,
        y,
        ax=axs[1],
    )

    # Make calibration plot
    # axs[2] = uct.plot_calibration(pred_mean, pred_std, y, ax=axs[2])
    axs[2] = uct.plot_calibration(
        pred_mean, pred_std, y, ax=axs[2], prop_type=prop_type
    )

    # Adjust subplots spacing
    fig.subplots_adjust(wspace=0.25)

    if title:
        fig.suptitle(title)

    # Save figure
    if savefig:
        uct.viz.save_figure(plot_save_str, "png", white_background=True)


def ReliabilityDiagram(
    preds, labels, uncertainties, n_bins=10, width=0.06, prop_type="interval"
):
    # MACE

    exp_proportions, obs_proportions = get_proportion_lists_vectorized(
        preds, uncertainties, labels, n_bins=n_bins, prop_type=prop_type
    )
    mace = uct.metrics_calibration.mean_absolute_calibration_error(
        preds, uncertainties, labels, num_bins=n_bins, prop_type=prop_type
    )

    # SUCE

    # scaler_uncertainty = MinMaxScaler()
    # uncertainties = torch.from_numpy(
    # scaler_uncertainty.fit_transform(uncertainties.reshape(-1, 1))
    # )
    uncertainties = torch.from_numpy(uncertainties).unsqueeze(1)

    errors = preds - labels

    # scaler_residual = MinMaxScaler()
    # errors = torch.from_numpy(scaler_uncertainty.fit_transform(errors.reshape(-1, 1)))
    errors = torch.from_numpy(errors).unsqueeze(1)

    min_limit = torch.min(uncertainties)
    max_limit = torch.max(uncertainties)
    bin_boundaries = torch.linspace(
        min_limit,
        max_limit,
        n_bins + 1,
    )
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    errors_in_bin_list = []
    avg_entropy_in_bin_list = []
    bin_boundaries_chosen = []

    uce = torch.zeros(
        1,
    )

    for index, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        # Calculate |uncert - err| in each bin
        in_bin = uncertainties.gt(bin_lower.item()) * uncertainties.le(bin_upper.item())

        prop_in_bin = in_bin.float().mean()  # |Bm| / n

        if prop_in_bin.item() > 0.0:
            errors_in_bin = errors[in_bin].float().mean()  # err()
            avg_entropy_in_bin = uncertainties[in_bin].mean()  # uncert()
            suce += torch.abs(avg_entropy_in_bin - errors_in_bin) * prop_in_bin

            errors_in_bin_list.append(errors_in_bin)
            avg_entropy_in_bin_list.append(avg_entropy_in_bin)
            bin_boundaries_chosen.append(bin_boundaries[index])

    err_in_bin = torch.tensor(
        errors_in_bin_list,
    )
    avg_uncertainty_in_bin = torch.tensor(
        avg_entropy_in_bin_list,
    )

    # Figures plots

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12, 6), constrained_layout=True)
    fig.suptitle(
        f"Reliability diagrams \n MACE = {mace:.4f}; SUCE = {suce.item():.4f}",
        fontsize=12,
    )
    # plot ece diagram
    # plot parity line
    ax[0].plot([0, 1], [0, 1], linestyle="--", color="red")

    step = 1 / n_bins

    for b in range(len(exp_proportions)):
        # expected
        ax[0].bar(exp_proportions[b], exp_proportions[b], width=width, color="pink")
        # true
        ax[0].bar(
            exp_proportions[b], obs_proportions[b], width=width, color="blue", alpha=0.3
        )

    exp_patch = mpatches.Patch(color="pink", label="Expected")
    act_patch = mpatches.Patch(color="blue", alpha=0.3, label="Actual")

    ax[0].set_xlabel("Expected Proportion in Interval", fontsize=20)
    ax[0].set_ylabel("Predicted Proportion in Interval", fontsize=20)

    # plot suce diagram
    # plot parity line
    ax[1].plot(
        [min_limit, max_limit], [min_limit, max_limit], linestyle="--", color="red"
    )
    diff = avg_uncertainty_in_bin - torch.stack(bin_boundaries_chosen)

    adjusted_y = avg_uncertainty_in_bin + diff
    adjusted_y /= adjusted_y.max()

    for b in range(len(err_in_bin)):
        # expected
        ax[1].bar(avg_uncertainty_in_bin[b], adjusted_y[b], width=width, color="pink")

        # true
        ax[1].bar(
            avg_uncertainty_in_bin[b],
            err_in_bin[b],
            width=width,
            color="blue",
            alpha=0.3,
            label="Actual",
        )
    ax[1].set_xlabel("Scaled Average Uncertainty in Bin", fontsize=20)
    ax[1].set_ylabel("Scaled Average Residual in Bin", fontsize=20)

    ax[0].plot(exp_proportions, obs_proportions, linestyle="-.", color="black")

    ax[1].plot(avg_uncertainty_in_bin, err_in_bin, linestyle="-.", color="black")
