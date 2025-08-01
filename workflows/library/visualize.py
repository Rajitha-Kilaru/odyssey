import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


def histogram(
    df: pd.DataFrame,
    prop: str,
    xlim=None,
    ylim=None,
    font_scale: float = 0.2,
    subplots: tuple = (1, 3),
    colors: list = ["blue", "orange", "green"],
    figure_size: tuple = (4.7, 4.27),
    plot_average: bool = True,
    text_angle: float = 0,
    mean_value_font_size: int = 3,
    fig_dpi: int = 300,
    style: str = "white",
    stat: str = "count",
    palette: str = "Set2_r",
) -> plt:
    """Plot Histogram from DataFrames generated from LibraryAssessment

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame created from LibraryAsessment class.
    prop : str
        Name of the property you want to plot.
    xlim : tuple, optional
        Tuple with lower and upper limit of x axis, by default None
    ylim : tuple, optional
        Tuple with lower and upper limits of y axis, by default None
    font_scale : float, optional
        The scaling using for the fonts, by default 0.2
    subplots : tuple, optional
        Number of suplots to use, by default (1, 3)
    colors : list, optional
        A list of colors to keep consistency, by default ["blue", "orange", "green"]
    figure_size : tuple, optional
        Dimension of the figure, by default (4.7, 4.27)
    plot_average : bool, optional
        Whether we place a vertical line with the average of the distribution,
        by default True
    text_angle : int, optional
        Degree in which we rotate labels, by default 0
    mean_value_font_size : int, optional
        The font size for the mean value we plot when you plot the average of
        distribution, by default 3
    fig_dpi : int, optional
        DPI to visualize and save figures, by default 300
    style : str, optional
        Style of the seaborn plot, by default 'white'
    stat: str, optional
        Type of stat to be used to plot the histogram, by default 'density'
    palette: str, optional
        Supported palette of color. Default is 'Set2_r'
    """

    sns.set(
        rc={
            "figure.figsize": figure_size,
            "figure.dpi": fig_dpi,
            "savefig.dpi": fig_dpi,
        },
        palette=palette,
        # context="talk",
        style="white",
        font_scale=font_scale,
    )

    x, y = subplots
    fig, ax = plt.subplots(x, y)

    dataset_names = df["dataset_name"].unique()

    for index, name in enumerate(dataset_names):
        df_ = df[df["dataset_name"] == name]
        sns.histplot(df_, x=prop, ax=ax[index], color=colors[index], stat=stat)
        if plot_average:
            # plot the lines
            prop_mean = df_[prop].mean()
            ax[index].axvline(x=prop_mean, c="k", ls="--", lw=0.5)

            ax[index].text(
                prop_mean,
                0.95,
                f"Ave(X) = {prop_mean:.2f}",
                color="r",
                ha="right",
                va="top",
                rotation=text_angle,
                transform=ax[index].get_xaxis_transform(),
                fontsize=mean_value_font_size,
            )
            ax[index].set_title(name)

        if ylim is not None:
            ax[index].set(ylim=ylim)

        if xlim is not None:
            ax[index].set(xlim=xlim)
    plt.tight_layout()
    return plt


def demerit_scores(
    df,
    figure_size: tuple = (4.7, 2.27),
    fig_dpi: int = 300,
    palette: str = "Set2_r",
    style: str = "white",
    bins: list = [-1, 20, 50, 100, 300],
    bins_labels: list = [
        "(0, 20)",
        "(20, 50)",
        "(50, 100)",
        "> 100",
    ],
    xticks_rotation: int = 30,
    prop: str = "demerit_score",
    font_scale: float = 0.25,
    columns: list = None,
) -> plt:
    """Generate demerit scores plot

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame from LibraryAssessment class.
    figure_size : tuple, optional
        The size of the figure, by default (4.7, 4.27)
    fig_dpi : int, optional
        DPI of, by default 300
    palette : str, optional
        Official supported palettes, see the seaborn website for more options, by default "Set2_r"
    style : str, optional
        Plot style, see the seaborn website for more options, by default "white"
    bins : list, optional
        Define ranges to bin demerit scores, by default [-1, 20, 50, 100, 300]
    bins_labels : list, optional
        Bin labels, by default [ "(0, 20)", "(20, 50)", "(50, 100)", "> 100", ]
    xticks_rotation : int, optional
        Rotation angle for xticks, by default 30
    prop : str, optional
        The column name, if using LibraryAssessment class, by default "demerit_score"
    font_scale : float, optional
        The font scaling, by default 0.25
    columns : list
        A list with the order of columns, by default None.

    Returns
    -------
    plt
        A demerit scores plot.
    """

    sns.set(
        rc={
            "figure.figsize": figure_size,
            "figure.dpi": fig_dpi,
            "savefig.dpi": fig_dpi,
        },
        palette=palette,
        # context="talk",
        style=style,
        font_scale=font_scale,
    )

    fig, ax = plt.subplots(1, 1)

    results_demerit_score = df.dropna(subset=[prop]).reset_index()
    results_demerit_score["binned"] = None

    binned = []

    for name in results_demerit_score.dataset_name.unique():
        df_ = results_demerit_score[results_demerit_score.dataset_name == name]
        binned += pd.cut(df_[prop], bins=bins, labels=bins_labels).to_list()

    results_demerit_score["binned"] = binned

    results_demerit_score = (
        results_demerit_score.groupby(by="dataset_name")
        .binned.value_counts(normalize=True)
        .mul(100)
        .unstack()
    )

    if columns is None:
        ax = results_demerit_score.plot.bar(rot=0, stacked=True, ax=ax)
    else:
        ax = results_demerit_score.loc[columns].plot.bar(rot=0, stacked=True, ax=ax)

    for index, container in enumerate(ax.containers):
        labels = [
            f"{v.get_height():.2f}%" if v.get_height() > 0 else "" for v in container
        ]

        ax.bar_label(
            container,
            labels=labels,
            label_type="center",
        )
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    plt.xticks(rotation=xticks_rotation)
    plt.tight_layout()
