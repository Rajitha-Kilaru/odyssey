import logging
import sys
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import IPythonConsole
from tqdm.notebook import tqdm
import timeout_decorator


tqdm.pandas()

logging.getLogger().setLevel(logging.INFO)


@timeout_decorator.timeout(2)
def parse_and_plot(results, timeout=2, pysmiles_path=None, maxmols=None):
    """Parse dataframe and plot molecules


    Parameters
    ----------
    results : obj
        DataFrame with SMILES.
    timeout : int
        Time in seconds to try RDKIT. Default is 60 seconds.
    pysmiles_path : str
        Path to your pysmiles. Example: "/home/git/pysmiles"
    maxmols : int
        Maximum number of molecules to put in the grid.

    Returns
    -------
    DataFrame with parsed SMILES, and grid with molecules to visualize.
    Notes
    -----
    You need to read the CSV file as follows:

        >>> df = pd.read_csv("decoded_smiles.csv", header=None)

    """
    if pysmiles_path is not None:
        sys.path.append(pysmiles_path)

    from pysmiles import read_smiles

    invalid_pysmiles = []

    logging.info("Starting PySMILES check...")

    for index, row in tqdm(results.iterrows(), total=len(results)):
        try:
            read_smiles(row.values[0])
        except:
            invalid_pysmiles.append(index)

    results_parsed = results.drop(invalid_pysmiles)

    logging.info("Finished PySMILES check.")
    logging.info("Starting RDKIT check...")

    invalid_rdkit = []

    for index, row in tqdm(results_parsed.iterrows(), total=len(results_parsed)):
        m = Chem.MolFromSmiles(row.values[0])

        if m is None:
            invalid_rdkit.append(index)

    logging.info("Finished RDKIT check")

    IPythonConsole.drawOptions.addStereoAnnotation = True

    results_parsed.drop(invalid_rdkit, inplace=True)

    ms = [Chem.MolFromSmiles(row.values[0]) for i, row in results_parsed.iterrows()]
    results_parsed["Mol"] = ms

    if maxmols is None:
        return results_parsed, None
    else:
        return (
            results_parsed,
            Draw.MolsToGridImage(
                ms,
                subImgSize=(500, 500),
                useSVG=True,
                molsPerRow=4,
                maxMols=maxmols,
            ),
        )
