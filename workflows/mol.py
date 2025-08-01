import rdkit
import numpy as np
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import Chem


def get_morgan_fingerprint(
    smiles: str,
    radius: int = 3,
    nBits: int = 2048,
    numpy: bool = True,
    useChirality: bool = False,
) -> np.array:
    """Get Morgan Fingerprint

    Parameters
    ----------
    smiles : str
        SMILES of a molecule.
    radius : int, optional
        Radius for Morgan Fingerprint, by default 3
    nBits : int, optional
        Number of bits, by default 124
    numpy : bool, optional
        Whether we are returning a numpy array or not. Default is True.
    useChirality: bool, option
        Whether we use chirality. Default is False.

    Returns
    -------
    fingerprint
        A Morgan fingerprint of the specified SMILES.
    """
    try:
        mol = rdkit.Chem.MolFromSmiles(smiles)
    except TypeError:
        print("TypeError Detected on get_morgan_fingerprint")
        return np.nan

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol, useChirality=True, radius=radius, nBits=nBits, bitInfo=dict()
    )
    if numpy:
        return np.frombuffer(bytes(fp.ToBitString(), "utf-8"), "u1") - ord("0")
    else:
        return fp


def get_murdockscaffold(
    mol: rdkit.Chem.Mol, remove_stereo_chem: bool = False, variant: str = None
) -> str:
    """Get Murdock Scaffold

    Parameters
    ----------
    mol : object
        An RDKIT `Mol` object.
    remove_stereo_chem : bool, optional
        Whether we remove stereo-chemistry, by default False.
    variant : str, optional
        The variant computation of Murdock scaffold, by default None.

    Returns
    -------
    SMILES
        A SMILES string with the Murdock Scaffold.

    Notes
    -----
    See this discussion on Github
    (https://github.com/rdkit/rdkit/discussions/6844) for more information about
    the variants of Murcko Scaffolds.
    """

    if remove_stereo_chem:
        Chem.RemoveStereochemistry(mol)

    scaff = MurckoScaffold.GetScaffoldForMol(mol)

    if variant is None:
        pass
    if variant == "csk":
        scaff = MurckoScaffold.MakeScaffoldGeneric(scaff)
    return Chem.MolToSmiles(scaff)


def smiles2cansmiles(smiles, isomericSmiles: bool = False) -> str:
    """Convert SMILES to CAN_SMILES

    Parameters
    ----------
    smiles : str
        A string with a compliant SMILES string.
    isomericSmiles : bool, optional
        Whether we want to return isomeric SMILES, by default False.

    Returns
    -------
     CAN_SMILES
        A canonical smiles from input.
    """
    try:
        return Chem.MolToSmiles(
            Chem.MolFromSmiles(smiles, True), isomericSmiles=isomericSmiles
        )
    except:
        return np.nan
