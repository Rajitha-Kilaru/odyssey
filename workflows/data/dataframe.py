import rdkit
import pandas as pd
from rdkit import Chem
from tqdm.notebook import tqdm


def preparation(
    df: pd.DataFrame,
    smiles_column_name: str,
    subset: list = "SMILES",
    axis: int = 0,
    canonical: bool = True,
) -> (pd.DataFrame, list):
    """Prepare dataframes

    Parameters
    ----------
    df : obj
        A pandas dataframe.
    smiles_column_name : str
        Name of column containing SMILES strings.
    subset : str, or list
        String with the column used as subseti to drop if they are not numbers.
        It can be smiles strings or any other column in your dataframe.
    axis : int
        The axis for the dataframe.

    Return
    ------
        df, invalid_smiles tuple with prepared dataframe.
    """

    if isinstance(subset, list) == False:
        subset = [subset]

    print(f"Dropping subset {subset}")
    df = df.dropna(subset=subset, axis=axis).reset_index(drop=True)
    print(f"Done...\n")

    invalid_smiles = []

    print(f"Checking for invalid {smiles_column_name}...")
    for index, row in tqdm(df.iterrows(), total=len(df)):
        try:
            smi = row[smiles_column_name]
            m = rdkit.Chem.MolFromSmiles(smi, canonical)
        except TypeError:
            print(f"Problem with SMILE {smi}.")
            invalid_smiles.append(index)

        if m is None:
            invalid_smiles.append(index)

    if len(invalid_smiles) > 0:
        df.drop(index=invalid_smiles, inplace=True)

    return df, invalid_smiles


def remove_duplicates(
    df: pd.DataFrame,
    groupby: str,
    property_column: str,
    drop_columns: list = [],
    strategy: str = "mean",
) -> pd.DataFrame:
    """Remove duplicates


    Parameters
    ----------
    df : obj
        A pandas DataFrame.
    groupby : str
        A string to group the dataframe by.
    property_column : str
        A string with the name of column result.
    drop_columns : list
        A list with columns to drop.
    strategy : str
        Strategy to deduplicate, by default is 'mean'.

    Return
    ------
        dedup -- a deduplicated dataframe
    """

    SUPPORTED_STRATEGY = ["mean"]
    assert (
        strategy in SUPPORTED_STRATEGY
    ), f"Strategy {strategy} is not supported, please use {SUPPORTED_STRATEGY}."

    if len(drop_columns) > 0:
        try:
            df.drop(labels=drop_columns, axis=1, inplace=True)
        except:
            print(f"Woops, I could not remove {drop_columns}")

    columns = df.columns.to_list()
    property_index = columns.index(property_column)

    print("Grouping and deduplicating")
    grouping = df.groupby(groupby)

    dedup_, duplicated_elements = [], []

    for g in tqdm(grouping.groups, total=len(grouping)):
        group_ = grouping.get_group(g)

        if len(group_) > 1:
            duplicated_elements.append(group_[groupby].unique()[0])

        row_to_append = group_.values.tolist()

        if strategy == "mean":
            value = group_[property_column].mean()
            row_to_append[0][property_index] = value

        dedup_.append(row_to_append[0])

    dedup = pd.DataFrame(
        dedup_,
        columns=columns,
    )
    del dedup_

    dedup.loc[:, "NOTES"] = None
    dedup.loc[dedup[groupby].isin(duplicated_elements), "NOTES"] = (
        "This molecule was duplicated."
    )

    return dedup, duplicated_elements


def sdf2dataframe(sdf: str) -> pd.DataFrame:
    """Convert SDF to DataFrame

    Parameters
    ----------
    sdf : str
        PATH with SDF file to process

    Returns
    -------
    pd.DataFrame
        DataFrame with CAN_SMILES and properties available.
    """
    suppl = Chem.SDMolSupplier(sdf)

    results = {"CAN_SMILES": []}

    for index, mol in enumerate(suppl):
        if mol is not None:
            smiles = Chem.MolToSmiles(mol, True)
            results["CAN_SMILES"].append(smiles)
            property_names = mol.GetPropNames()
            for prop in property_names:
                if results.get(prop, None) is None:
                    results[prop] = []
                results[prop].append(mol.GetProp(prop))

    return pd.DataFrame.from_dict(results)
