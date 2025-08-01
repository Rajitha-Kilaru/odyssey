import torch
import numpy as np
from scipy import stats

from annoy import AnnoyIndex
from workflows.mol import get_morgan_fingerprint


def get_proportion_lists_vectorized(
    y_pred: np.ndarray,
    y_std: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 100,
    recal_model=None,
    prop_type: str = "interval",
) -> tuple[np.ndarray, np.ndarray]:
    """Arrays of expected and observed proportions

    Returns the expected proportions and observed proportion of points falling into
    intervals corresponding to a range of quantiles.
    Computations here are vectorized for faster execution, but this function is
    not suited when there are memory constraints.

    Args:
        y_pred: 1D array of the predicted means for the held out dataset.
        y_std: 1D array of the predicted standard deviations for the held out dataset.
        y_true: 1D array of the true labels in the held out dataset.
        n_bins: number of discretizations for the probability space [0, 1].
        recal_model: an sklearn isotonic regression model which recalibrates the predictions.
        prop_type: "interval" to measure observed proportions for centered prediction intervals,
                   and "quantile" for observed proportions below a predicted quantile.

    Returns:
        A tuple of two numpy arrays, expected proportions and observed proportions

    """

    # Check that input arrays are flat
    # assert_is_flat_same_shape(y_pred, y_std, y_true)
    # Check that input std is positive
    # assert_is_positive(y_std)
    # Check that prop_type is one of 'interval' or 'quantile'
    assert prop_type in ["interval", "quantile"]

    # Compute proportions
    exp_proportions = np.linspace(0, 1, n_bins)
    # If we are recalibrating, input proportions are recalibrated proportions
    if recal_model is not None:
        in_exp_proportions = recal_model.predict(exp_proportions)
    else:
        in_exp_proportions = exp_proportions

    residuals = y_pred - y_true
    normalized_residuals = (residuals.flatten() / y_std.flatten()).reshape(-1, 1)
    norm = stats.norm(loc=0, scale=1)
    if prop_type == "interval":
        gaussian_lower_bound = norm.ppf(0.5 - in_exp_proportions / 2.0)
        gaussian_upper_bound = norm.ppf(0.5 + in_exp_proportions / 2.0)

        above_lower = normalized_residuals >= gaussian_lower_bound
        below_upper = normalized_residuals <= gaussian_upper_bound

        within_quantile = above_lower * below_upper
        obs_proportions = np.sum(within_quantile, axis=0).flatten() / len(residuals)
    elif prop_type == "quantile":
        gaussian_quantile_bound = norm.ppf(in_exp_proportions)
        below_quantile = normalized_residuals <= gaussian_quantile_bound
        obs_proportions = np.sum(below_quantile, axis=0).flatten() / len(residuals)

    return exp_proportions, obs_proportions


def diff5nn(
    training_set,
    test_set,
    smiles_column_name,
    property_column_name,
    strategy="spotify",
    n_trees=1000,
    distance="euclidean",
    n_neighbors=6,
    reduction="nn",
    pred_path=None,
):
    """Compute Diff5NN

    Parameters
    ----------
    training_set : obj
        DataFrame with training set.
    test_set : obj
        DataFrame with test set.
    smiles_column_name : str
        Name of SMILES column in training_set and test_set DataFrames.
    property_column_name : str
        Name of the physicochemical property column in both DataFrames.
    strategy : str
        Whether we are going to use sklearn or spotify nearest neighbor algorithm.
    n_trees : int
        Number of trees used in the algorithm.
    distance : str
        Type of distance used, by default 'euclidean'.
    n_neighbors : int
        Number of neighbors to get from the algorithm. You need to specify n + 1 neighbors.
    reduction : str
        Whether we are reporting diff5nn or meandiff5nn
    pred_path : str
        Path with DataFrame with predictions.

    Returns
    -------
    diff5_results, rmse
        Diff5NN and rmse lists with results for the test set only.

    """
    reductions = ["diff5nn", "meandiff5nn"]
    assert reduction in reductions, f"Supported reductions are {reductions}"

    print("Getting Morgan fingerprints for training set")
    training_set["morgan"] = training_set.progress_apply(
        lambda row: get_morgan_fingerprint(row[smiles_column_name]), axis=1
    )
    training_set["origin"] = "training"

    print("Getting Morgan fingerprints for test set")
    test_set["morgan"] = test_set.progress_apply(
        lambda row: get_morgan_fingerprint(row[smiles_column_name]), axis=1
    )
    test_set["origin"] = "test"

    # Transform data
    all_data = pd.concat([training_set, test_set])
    scaler = StandardScaler()
    X = scaler.fit_transform(np.array(all_data.morgan.to_list()))

    if strategy == "spotify":
        f = len(training_set.iloc[0].morgan)

        t = AnnoyIndex(f, distance)  # Length of item vector that will be indexed

        for index, row in tqdm(enumerate(X), total=len(all_data)):
            t.add_item(index, row)

        t.build(n_trees)  # 10 trees
        t.save(f"morgan_n_trees_{n_trees}.ann")
        u = AnnoyIndex(f, distance)
        u.load(f"morgan_n_trees_{n_trees}.ann")  # super fast, will just mmap the file

        diff5_results = []

        for index, row in tqdm(
            all_data[all_data["origin"] == "test"].iterrows(), total=len(test_set)
        ):
            closest = u.get_nns_by_item(
                index, n_neighbors
            )  #  find the n_neighbors nearest neighborsfrom annoy import AnnoyIndex
            nn = all_data.iloc[closest]
            nn = nn[nn["origin"] == "training"].head(5)

            if reduction == "diff5nn":
                result = abs(
                    row[property_column_name] - nn[property_column_name].mean()
                )
            else:
                result = abs(
                    row[property_column_name] - test_set[property_column_name].mean()
                )

            diff5_results.append(result)

        if pred_path is not None:
            pred = pd.read_csv(pred_path)
            rmse = np.sqrt(
                mean_squared_error(
                    test_set[property_column_name], pred[property_column_name]
                )
            )

        else:
            rmse = None
        return diff5_results, rmse
    else:
        raise NotImplementedError("To be implemented.")


def uce(probability_scores, labels, uncertainties, n_bins=10, task="binary"):
    """Compute  Uncertainty Calibration Error

    Parameters
    ----------
    probability_scores : tensor
        Pytorch tensor with probability scores.
    labels : tensor
        Pytorch tensor with labels.
    uncertainties : tensor
        Pytorch tensor with uncertainties.
    n_bins : int
        Number of bins. Default is 10.
    task : str
        Which type of task. Supported are "binary"

    Returns
        uce, err_in_bin, avg_uncertainty_in_bin which are uncertainty
        calibration error, average error in bin and average uncertainty in bin
        respectively.
    -------

    """
    assert task == "binary", f"{task} is not implemented yet."
    d = probability_scores.device
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=d)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    if task == "binary":
        predictions = torch.round(probability_scores)
    errors = predictions.ne(labels)
    errors_in_bin_list = []
    avg_uncertainty_in_bin_list = []

    uce = torch.zeros(1, device=d)

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Calculate |uncert - err| in each bin
        in_bin = uncertainties.gt(bin_lower.item()) * uncertainties.le(bin_upper.item())

        prop_in_bin = in_bin.float().mean()  # |Bm| / n

        if prop_in_bin.item() > 0.0:
            errors_in_bin = errors[in_bin].float().mean()  # err()
            avg_uncertainty_in_bin = uncertainties[in_bin].mean()  # uncert()
            uce += torch.abs(avg_uncertainty_in_bin - errors_in_bin) * prop_in_bin

            errors_in_bin_list.append(errors_in_bin)
            avg_uncertainty_in_bin_list.append(avg_uncertainty_in_bin)

    err_in_bin = torch.tensor(errors_in_bin_list, device=d)
    avg_uncertainty_in_bin = torch.tensor(avg_uncertainty_in_bin_list, device=d)

    return uce, err_in_bin, avg_uncertainty_in_bin


def avu(
    pred_scores,
    pred_cls,
    target_labels,
    uncertainty,
    num_classes=2,
    threshold_certain=0.2,
    eps=1e-10,
):
    """Compute accuracy vs uncertainty loss

    Parameters
    ----------
    pred_scores : tensor
        Predicted class scores.
    pred_cls : tensor
        Predicted classes.
    target_labels : tensor
        Target labels.
    uncertainty : tensor
        Uncertainty predictions.
    num_classes : int
        Number of classes, by default 2 for binary classification.
    threshold_certain : float
        Threshold to separate certain from uncertain predictions.
    eps : float
        An epsilon to avoid indeterminations.

    Returns
    -------
        avu loss value.

    Notes
    -----
    See: Krishnan, Ranganath, and Omesh Tickoo. 'Improving model
    calibration with accuracy versus uncertainty optimization.' Advances
    in Neural Information Processing Systems 33 (2020): 18237-18248.
    """

    assert (threshold_certain != None) & (
        threshold_certain > 0
    ), f"You need to set threshold_certain to use the {with_correction} correction of the loss function"

    n_au_mask = (pred_cls == target_labels) & (
        uncertainty > threshold_certain
    ).squeeze()
    n_au = torch.sum(pred_scores[n_au_mask] * torch.tanh(uncertainty[n_au_mask]))

    n_ac_mask = (pred_cls == target_labels) & (
        uncertainty <= threshold_certain
    ).squeeze()
    n_ac = torch.sum(pred_scores[n_ac_mask] * (1 - torch.tanh(uncertainty[n_ac_mask])))

    n_ic_mask = (pred_cls != target_labels) & (
        uncertainty <= threshold_certain
    ).squeeze()
    n_ic = torch.sum(
        (1 - pred_scores[n_ic_mask]) * (1 - torch.tanh(uncertainty[n_ic_mask]))
    )

    n_iu_mask = (pred_cls != target_labels) & (
        uncertainty > threshold_certain
    ).squeeze()
    n_iu = torch.sum((1 - pred_scores[n_iu_mask]) * torch.tanh(uncertainty[n_iu_mask]))

    print("n_ac avuc_avu", n_ac)
    print("n_au avuc_avu", n_au)
    print("n_ic avuc_avu", n_ic)
    print("n_iu avuc_avu", n_iu)

    print("n_ac avuc_avu raw", torch.sum(n_ac_mask).float())
    print("n_au avuc_avu raw", torch.sum(n_au_mask).float())
    print("n_ic avuc_avu raw", torch.sum(n_ic_mask).float())
    print("n_iu avuc_avu raw", torch.sum(n_iu_mask).float())

    result = (n_ac + n_iu) / (n_ac + n_au + n_ic + n_iu + eps)

    return result.item()
