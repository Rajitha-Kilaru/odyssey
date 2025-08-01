import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Union
import scipy.stats as stats
import seaborn as sns


def parity(
    true: list | npt.NDArray,
    predictions: list | npt.NDArray,
    scores: bool = False,
    return_scores: bool = False,
    filename: str = None,
    fig: plt.figure = None,
    ax: plt.axes = None,
    figsize: tuple = (6, 6),
    scores_text_pos: tuple = None,
    scores_only: bool = False,
    uncertainties: list | npt.NDArray = None,
    color: str = "red",
    hue: str = None,
    **kwargs,
) -> Union[plt.figure, list]:
    """A parity plot function

    Parameters
    ----------
    true : list or ndarray
        Targets or true values.
    predictions : list or ndarray
        Model predictions in a list.
    scores : bool
        Print scores in parity plot.
    return_scores : bool
        Return scores.
    filename : str
        A name to save the plot to a file. If filename is non existent, we
        call plt.show().
    ax : obj
        Pass an axes matplotlib object.
    figsize : tuple
        Figure size, by default (6, 6).
    scores_text_pos : tuple
        Set position of scores test in plot.
    color : str or list
        Color of the points in the plot.
    uncertainties : list or ndarray
        Uncertainties of the predictions.
    scores_only : bool
        Return only the scores without plotting.
    hue : str
        Column name in the dataframe to use for color coding.
    Notes
    -----
    kwargs accepts all valid keyword arguments for matplotlib.pyplot.savefig.
    """

    # Compute scores
    rmse = np.sqrt(mean_squared_error(true, predictions))
    mae = mean_absolute_error(true, predictions)
    correlation = r2_score(true, predictions)
    # Calculate the Spearman correlation coefficient
    rho, p_value = stats.spearmanr(true, predictions)
    all_scores = {"RMSE": rmse, "MAE": mae, "R2": correlation, "rho": rho}

    if scores_only:
        return None, all_scores

    min_val = min(true)
    max_val = max(true)

    if fig is None:
        fig = plt.figure(figsize=figsize)

    if ax is None:
        ax = fig.add_subplot(111)

    # Create the scatter plot
    sns.scatterplot(
        x=true, y=predictions, ax=ax, color=color, s=20, edgecolor=None, hue=hue
    )

    if uncertainties is not None:
        ax.errorbar(
            true,
            predictions,
            yerr=uncertainties,
            fmt="o",
            color=color,
            ms=4,
            elinewidth=0.6,
            ecolor="black",
            capsize=2,
        )

    ax.plot([min_val, max_val], [min_val, max_val], "k-", lw=0.3)
    ax.set_xlabel("True Values")
    ax.set_ylabel("Predictions")

    if scores:
        if scores_text_pos is not None:
            min_val, max_val = scores_text_pos

        ax.text(
            min_val,
            max_val,
            "R-squared = {:.2f} \n"
            r"              $\rho$ = {:.2f}"
            "\n       RMSE = {:.2f}\n"
            "         MAE = {:.2f}\n".format(correlation, rho, rmse, mae),
            fontsize=5,
            verticalalignment='bottom'
        )
    
    if filename is None and ax is None:
        if return_scores:
            return plt, ax, all_scores
        else:
            return plt, ax
    elif filename is None and ax is not None:
        if return_scores:
            return ax, all_scores
        else:
            return ax
    else:
        plt.savefig(filename, **kwargs)
