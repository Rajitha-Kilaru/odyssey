import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from medchem.structural.lilly_demerits import LillyDemeritsFilters
from tqdm.auto import tqdm
from workflows.mol import get_murdockscaffold


class LibraryAssessment(object):

    def __init__(self, results: pd.DataFrame = None) -> None:
        """Assess a library from their SDF file

        Parameters
        ----------
        results : pd.DataFrame
            If you already have a DataFrame from LibraryAssessment class, you
            can pass the object here and compute extra classmethods, e.g.,
            scaffold_analysis.
        """
        if results is None:
            self.results = []
        else:
            self.results = [results]

    def compute_rules(
        self,
        sdf_file=None,
        dataset_name: None = str,
        remove_stereo_chem: bool = False,
        return_dataframe: bool = False,
        variant=None,
        lillymedchemrules: bool = True,
        smiles_column=None,
    ) -> pd.DataFrame:
        """Compute most common set of rules

        Parameters
        ----------
        sdf_file : str
            Path with file containing SDFs.
        dataset_name : str
            Name to the dataset.
        remove_stereo_chem : bool, optional
            Whether we remove stereochemistry, by default False
        return_dataframe : bool
            If you want the class method to return the dataframe, by default False
        variant : str, optional
            The variant to compute the Murcko Scaffold, by default None. Options
            are: 'csk'.
        lillymedchemrules : bool
            If you want to compute the Lilly Medchem Rules, by default True
        smiles_column : srt
            Name of smiles column in case you are instantiating the class with a Dataframe.
        Returns
        -------
        pd.DataFrame
            Dataframe with molecular weight, HBA, HBD, LogP, TPSA, FSP3, QED,
            and Murcko Scaffold.
        """
        if len(self.results) == 0:
            assert (
                sdf_file is not None
            ), f"Please provide sdf file path or instantiate the class with a Dataframe"

        if len(self.results) > 0:
            assert (
                smiles_column is not None
            ), "Please provide a name for the SMILES column on your Dataframe"

        assert dataset_name is not None, "Please provide a dataset name"

        properties = {
            "molecular_weight": Descriptors.MolWt,
            "HBA": Descriptors.NOCount,
            "HBD": Descriptors.NHOHCount,
            "LogP": Descriptors.MolLogP,
            "TPSA": Descriptors.TPSA,
            "FSP3": Descriptors.FractionCSP3,
            "QED": Chem.QED.qed,
            "MurckoScaffold": get_murdockscaffold,
        }
        results = {prop: [] for prop in properties.keys()}

        if sdf_file is not None:
            print(f"Working with dataset {dataset_name}, located at {sdf_file}...")
            suppl = Chem.SDMolSupplier(sdf_file)

        if len(self.results) > 0:
            desc = "Computing Mol objects..."

            suppl = [
                Chem.MolFromSmiles(row[smiles_column])
                for index, row in tqdm(
                    pd.concat(self.results).iterrows(),
                    total=len(self.results[0]),
                    desc=desc,
                )
            ]
        desc = "Computing rules..."
        for mol in tqdm(suppl, total=len(suppl), desc=desc):
            for prop, func in properties.items():
                if prop == "MurckoScaffold":
                    results[prop].append(
                        func(
                            mol, remove_stereo_chem=remove_stereo_chem, variant=variant
                        )
                    )
                else:
                    results[prop].append(func(mol))

        results = pd.DataFrame.from_dict(results)
        results.loc[:, "dataset_name"] = dataset_name

        if lillymedchemrules:
            print("Computing Lilly Demerits...")
            demerits = LillyDemeritsFilters()
            lilly = demerits(suppl, progress=True)
            results = pd.concat([lilly, results], axis=1)

        self.results.append(results.copy())

        if return_dataframe:
            return results

    def get_scaffold_analysis(self, smiles_from_mol: bool = True) -> pd.DataFrame:
        """Perform Scaffold Analysis

        Returns
        -------
        pd.DataFrame
            A DataFrame with the results from analysis.
        smiles_from_mol : bool, optional
            Whether we compute smiles from Mol objects, by default True
        """
        results = self.get_dataframes(smiles_from_mol=smiles_from_mol)
        grouped = results.groupby(by="dataset_name")

        scaffolds = {
            "dataset",
            "library_size",
            "total_scaffolds",
            "average_compound_scaffold",
            "total_scaffolds_unique",
        }
        scaffolds = {k: [] for k in scaffolds}

        for name, group in grouped:
            total_scaffold = len(group.MurckoScaffold)
            scaffold_unique = len(group.MurckoScaffold.unique())
            ave_cmp_scaffold = group.groupby(by="MurckoScaffold").size().mean()

            scaffolds["dataset"].append(name)
            scaffolds["library_size"].append(len(group))
            scaffolds["total_scaffolds"].append(total_scaffold)
            scaffolds["average_compound_scaffold"].append(ave_cmp_scaffold)
            scaffolds["total_scaffolds_unique"].append(scaffold_unique)

        self.scaffolds = pd.DataFrame.from_dict(scaffolds)
        return self.scaffolds

    def get_dataframes(
        self, smiles_from_mol: bool = True, concatenate_on_axis: int = 0
    ) -> pd.DataFrame:
        """A method that returns DataFrame with results


        Parameters
        ----------
        smiles_from_mol : bool, optional
            Whether we compute smiles from Mol objects, by default True
        concatenate_on_axis : int
            Which axis is used to concatenate the results. Default is 0.

        Returns
        -------
        pd.DataFrame
            DataFrame with all library evaluation.
        """

        results_ = pd.concat(self.results, axis=concatenate_on_axis)

        if smiles_from_mol:
            smiles = [Chem.MolToSmiles(row.mol) for index, row in results_.iterrows()]
            results_.loc[:, "smiles"] = smiles  # This seems safe to do

        return results_

    def evaluate_internal_similarity(
        self,
        smiles_column: str = "smiles",
        number_neighbors: int = 5,
        ndigits: int = 3,
        groupby: str = "dataset_name",
        smiles_from_mol: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Evaluate internal Tanimoto Similarity

        Parameters
        ----------
        number_neighbors : int, optional
            The number of neighbors per molecule, by default 5
        smiles_column : str
            The column containing smiles strings.
        ndigits : int, optional
            The number of digits to round up the mean value, by default 3
        groupby : str, optional
            The string used to group pd.DataFrame, by default "dataset_name"
        smiles_from_mol : bool, optional
            Whether we compute smiles from Mol objects, by default True

        Returns
        -------
        (pd.DataFrame, pd.DataFrame)
            DataFrame with columns [f'{groupby}', 'internal_similarity', 'number_neighbors'],
            and full list with average similiarty of number_neighbors per compound.
        """
        results = self.get_dataframes(smiles_from_mol=smiles_from_mol)
        grouped_results = results.groupby(by=groupby)
        internal_similarity_df = {
            f"{groupby}",
            "internal_similarity",
            "number_neighbors",
        }
        internal_similarity_df = {k: [] for k in internal_similarity_df}

        desc = "Evaluating internal Tanimoto similarity..."
        top_values_mols = []
        for group_name, group in tqdm(
            grouped_results, total=len(grouped_results), desc=desc
        ):
            internal_similarity, top_values_mol = (
                LibraryAssessment._calculate_internal_similarity(
                    smiles_list=group[smiles_column].to_list(),
                    number_neighbors=number_neighbors,
                    ndigits=ndigits,
                )
            )
            internal_similarity_df[f"{groupby}"].append(group_name)
            internal_similarity_df["internal_similarity"].append(internal_similarity)
            internal_similarity_df["number_neighbors"].append(number_neighbors)

            _ = pd.DataFrame.from_dict(
                {
                    f"average_sim_{number_neighbors}_neighbors": np.array(
                        top_values_mol
                    )
                    .mean(axis=1)
                    .tolist()
                }
            )
            _.loc[:, f"{groupby}"] = group_name
            top_values_mols.append(_)

        return pd.DataFrame.from_dict(internal_similarity_df), pd.concat(
            top_values_mols
        )

    @staticmethod
    def _calculate_internal_similarity(
        smiles_list: list[str],
        number_neighbors: int,
        ndigits: int = 3,
    ) -> float:
        """Static method to calculate internal similarity

        Parameters
        ----------
        smiles_list : list[str]
            List with SMILES strings.
        number_neighbors : int
            Number of neighbors per molecule.
        ndigits : int, optional
            Number of digits to round mean value, by default 3

        Returns
        -------
        float
            Mean value with internal similarity.
        """
        molecules = [Chem.MolFromSmiles(smiles) for smiles in smiles_list]

        fingerprints = [
            AllChem.GetMorganFingerprintAsBitVect(molecule, 3, 2048, useChirality=False)
            for molecule in molecules
        ]

        values, top_values_mol = [], []
        for idx in tqdm(range(len(fingerprints) - 1), total=len(fingerprints) - 1):
            tempvalues = []
            tempvalues += DataStructs.BulkTanimotoSimilarity(
                fingerprints[idx], fingerprints[0:]
            )
            svalues = tempvalues
            svalues.sort(reverse=True)

            # this sets how many near neighbors to average over: "1:11" gives nearest 10 neighbors
            _ = list(range(1, number_neighbors + 2))
            initial, final = _[0], _[-1]
            topvalue = svalues[initial:final]
            del _
            top_values_mol.append(topvalue)

            for tv in topvalue:
                values.append(tv)

        mean = round(sum(values) / len(values), ndigits=ndigits)
        return (mean, top_values_mol)

    def evaluate_cross_similarity(
        self,
        reference_column: str,
        smiles_column: str,
        number_neighbors: int = 5,
        ndigits: int = 3,
        groupby: str = "dataset_name",
        smiles_from_mol: bool = True,
        allow_self: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Evaluate cross Tanimoto Similarity

        Parameters
        ----------
        reference_column : str
            The reference column with dataset that is used to compare against
            remainder.
        smiles_column : str
            The column containing smiles strings.
        number_neighbors : int, optional
            The number of neighbors per molecule, by default 5
        ndigits : int, optional
            The number of digits to round up the mean value, by default 3
        groupby : str, optional
            The string used to group pd.DataFrame, by default "dataset_name"
        smiles_from_mol : bool, optional
            Whether we compute smiles from Mol objects, by default True

        Returns
        -------
        (pd.DataFrame, pd.DataFrame)
            DataFrame with columns ['dataset_name', 'cross_similarity',
            'number_neighbors'], and reference dataframe with average similiarty
            w.r.t. other dataset.
        """

        # DataFrame ops
        results = self.get_dataframes(smiles_from_mol=smiles_from_mol)
        grouped_results = results.groupby(by=groupby)
        reference_data = grouped_results.get_group(reference_column).copy()
        columns = [
            "reference_dataset",
            "dataset_name",
            "number_neighbors",
            "cross_similarity",
        ]

        cross_similarity_df = {k: [] for k in columns}

        # Computation of cross tanimoto similarity
        desc = "Evaluating cross-Tanimoto similarity..."
        for dataset_name, group in tqdm(
            grouped_results, total=len(grouped_results), desc=desc
        ):
            print(dataset_name)
            if allow_self is False and dataset_name == reference_column:
                pass
            else:
                cross_similarity, top_values_mol = (
                    LibraryAssessment._calculate_cross_similarity(
                        smiles_list_x=reference_data[smiles_column].to_list(),
                        smiles_list_y=group[smiles_column].to_list(),
                        number_neighbors=number_neighbors,
                        ndigits=ndigits,
                    )
                )
                cross_similarity_df["reference_dataset"].append(reference_column)
                cross_similarity_df["dataset_name"].append(dataset_name)
                cross_similarity_df["cross_similarity"].append(cross_similarity)
                cross_similarity_df["number_neighbors"].append(number_neighbors)

                top_values_mol = np.array(top_values_mol)

                reference_data.loc[:, f"ave_sim_w_{dataset_name}"] = (
                    top_values_mol.mean(axis=1).tolist()
                )

        return (
            pd.DataFrame.from_dict(cross_similarity_df)[columns],
            reference_data,
        )

    @staticmethod
    def _calculate_cross_similarity(
        smiles_list_x: list[str],
        smiles_list_y: list[str],
        number_neighbors: int,
        ndigits: int = 3,
    ) -> tuple[float, list]:
        """Static method to calculate cross similarity

        Parameters
        ----------
        smiles_list_x : list[str]
            List with SMILES strings.
        smiles_list_y : list[str]
            List with SMILES strings.
        number_neighbors : int
            Number of neighbors per molecule.
        ndigits : int, optional
            Number of digits to round mean value, by default 3

        Returns
        -------
        float, list
            Mean value with cross similarity and cross similarity per molecule
            w.r.t. top neighbors.
        """
        molecules_x = [Chem.MolFromSmiles(smiles) for smiles in smiles_list_x]
        molecules_y = [Chem.MolFromSmiles(smiles) for smiles in smiles_list_y]

        fingerprints_x = [
            AllChem.GetMorganFingerprintAsBitVect(molecule, 3, 2048, useChirality=False)
            for molecule in molecules_x
        ]
        fingerprints_y = [
            AllChem.GetMorganFingerprintAsBitVect(molecule, 3, 2048, useChirality=False)
            for molecule in molecules_y
        ]

        values, top_values_mol = [], []

        for fingerprint_x in tqdm(fingerprints_x, total=len(fingerprints_x)):
            tempvalues = []
            tempvalues += DataStructs.BulkTanimotoSimilarity(
                fingerprint_x, fingerprints_y
            )
            svalues = tempvalues
            svalues.sort(reverse=True)

            # this sets how many near neighbors to average over: "1:11" gives nearest 10 neighbors
            _ = list(range(1, number_neighbors + 2))
            initial, final = _[0], _[-1]
            topvalue = svalues[initial:final]
            del _
            top_values_mol.append(topvalue)

            for tv in topvalue:
                values.append(tv)

        mean = round(sum(values) / len(values), ndigits=ndigits)
        return (mean, top_values_mol)
