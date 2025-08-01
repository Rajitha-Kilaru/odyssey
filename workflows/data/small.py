import pandas as pd
import matplotlib.pyplot as plt
from workflows.visualization import parity


def kfold_cross_validation(
    kf,
    df,
    molecular_representation,
    label_column,
    model,
    test=None,
    figures=False,
    smiles_column=None,
):
    """Kfold cross validation for small datasets

    Parameters
    ----------
    kf : object
        A KFold() instantiated object from sklearn.
    df : DataFrame
        A DataFrame with the data you are interested to model.
    molecular_representation : str
        Name of the column containing the molecular representation to use as
        input.
    label_column : str
        Name of the column containing labels.
    model : obj
        The sklearn model you intend to fit already instantiated using the
        parameters you want to set.
    test : DataFrame, optional
        A dataframe with the heldout test set, by default None. When using None,
        all the data in df is used as training and set.
    smiles_column : str
        If used, we will print how many compounds in the dataframe that we used
        for Kfold are contained in the test set.

    Returns
    -------
    DataFrames
        Scores, and predictions of test set in each fold when test is not None.
    """

    kfold_scores = []
    kfold_scores_validation, kfold_scores_test = [], []
    kfold_preds_validation = {f"Kfold{index}": None for index in range(kf.n_splits)}
    kfold_preds_test = {f"Kfold{index}": None for index in range(kf.n_splits)}

    if figures:
        fig, ax = plt.subplots(1, kf.n_splits, figsize=(20, 5))

    if test is not None and figures:
        fig1, ax1 = plt.subplots(1, kf.n_splits)

    for index, (train_mask, test_mask) in enumerate(kf.split(df)):

        X_ = df.iloc[train_mask][molecular_representation].to_list()
        y_ = df.iloc[train_mask][label_column].to_list()

        model.fit(X_, y_)

        # Validation set
        preds = model.predict(df.iloc[test_mask][molecular_representation].to_list())

        kfold_preds_validation[f"Kfold{index}"] = preds

        kfold_preds_validation[f"labels_Kfold{index}"] = df.iloc[test_mask][
            label_column
        ].to_list()

        args = (preds, df.iloc[test_mask][label_column].to_list())

        if figures:
            scores_only = False
            kwargs = {
                "scores": True,
                "scores_text_pos": (10, 86),
                "ax": ax[index],
                "return_scores": True,
                "fig": None,
                "scores_only": scores_only,
            }

        else:
            scores_only = True
            kwargs = {
                "scores": True,
                "scores_text_pos": (10, 86),
                "return_scores": True,
                "fig": None,
                "scores_only": scores_only,
            }

        _, scores = parity(*args, **kwargs)
        kfold_scores_validation.append(scores)

        if figures:
            ax[index].set_title(f"Kfold-{index}")

        if test is not None:
            if isinstance(smiles_column, str):
                leakage = (
                    df[molecular_representation]
                    .isin(test[molecular_representation])
                    .sum()
                )
                print(
                    f"There are {leakage} compounds of the training set in the test set."
                )

            # Test set
            preds = model.predict(test[molecular_representation].to_list())
            kfold_preds_test[f"Kfold{index}"] = preds

            labels_ = test[label_column].to_list()

            from sklearn.metrics import (
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )
            import numpy as np

            rmse = np.sqrt(mean_squared_error(labels_, preds))
            mae = mean_absolute_error(labels_, preds)
            r2 = r2_score(labels_, preds)
            print(f"K-fold {index} -- RMSE: {rmse}, MAE: {mae}, R2: {r2}")
            kfold_preds_test[f"labels_Kfold{index}"] = labels_
            args = (preds, labels_)

            if figures:
                scores_only = False
                kwargs = {
                    "scores": True,
                    "scores_text_pos": (10, 86),
                    "ax": ax1[index],
                    "return_scores": True,
                    "fig": None,
                    "scores_only": scores_only,
                }
            else:
                scores_only = True
                kwargs = {
                    "scores": True,
                    "scores_text_pos": (10, 86),
                    "return_scores": True,
                    "fig": None,
                    "scores_only": scores_only,
                }

            _, scores = parity(*args, **kwargs)
            kfold_scores_test.append(scores)

            if figures:
                ax1[index].set_title(f"Kfold-{index}")

    kfold_scores_validation = pd.concat(
        [pd.DataFrame(_, index=[i]) for i, _ in enumerate(kfold_scores_validation)]
    )
    try:
        kfold_preds_validation = pd.DataFrame.from_dict(kfold_preds_validation)
    except ValueError as e:
        # NOTE this hack was found at
        # https://stackoverflow.com/questions/19736080/creating-dataframe-Vfrom-a-dictionary-where-entries-have-different-lengths
        print(f"Dataframe cannot be created due to \n {e}")
        kfold_preds_validation = pd.DataFrame(
            dict([(k, pd.Series(v)) for k, v in kfold_preds_validation.items()])
        )
    if test is not None:
        kfold_scores_test = pd.concat(
            [pd.DataFrame(_, index=[i]) for i, _ in enumerate(kfold_scores_test)]
        )
        kfold_preds_test = pd.DataFrame.from_dict(kfold_preds_test)

        columns = [
            c for c in kfold_preds_test.filter(like="Kfold") if "labels" not in c
        ]
        columns_labels = [
            c for c in kfold_preds_test.filter(like="Kfold") if "labels" in c
        ]

        kfold_preds_test["mean_prediction"] = kfold_preds_test[columns].mean(axis=1)
        kfold_preds_test["variance"] = kfold_preds_test[columns].var(axis=1)
        # kfold_preds_test.insert(0, "Smiles", test.Smiles.to_list())
        kfold_preds_test[label_column] = test[label_column].to_list()
        # kfold_preds_test["source"] = test["source"].to_list()
        return (
            kfold_scores_validation,
            kfold_preds_validation,
            kfold_scores_test,
            kfold_preds_test,
        )
    else:
        return kfold_scores_validation, kfold_preds_validation
