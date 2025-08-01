import logging
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP


def get_logger(filename=None, level=None, format=None, filemode: str = "a") -> logging:
    """A wrapper to the logging python module
    This module is useful for cases where we need to log in a for loop
    different files. It also will allow more flexibility later on how the
    logging format could evolve.
    Parameters
    ----------
    filename : str, optional
        Name of logfile. If no filename is provided, we output to stdout.
    level : str, optional
        Level of logging messages, by default 'info'. Supported are: 'info'
        and 'debug'.
    format : str, optional
        Format of logging messages, by default '%(message)s'.
    filemode : str, optional
        If filename is specified, open the file in this mode. Defaults to
        "a". Supported modes are: "r" (read), "w" (write), "a" (append).
    Returns
    -------
    logger
        A logger object.
    """

    levels = {"info": logging.INFO, "debug": logging.DEBUG}

    if level is None:
        level = levels["info"]
    else:
        level = levels[level.lower()]

    if format is None:
        format = "%(message)s"

    # https://stackoverflow.com/a/12158233/1995261
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logger = logging.basicConfig(
        filename=filename, level=level, format=format, filemode=filemode
    )

    return logger


def find_partial_string(string, partial_string: str) -> str:
    """Finds a partial string in a given string and prints the extra character.

    Parameters
    ----------
    string : str
        The string to search.
    partial_string : str
        The partial string to find.

    Returns
    -------
    The index of the first occurrence of the partial string in the string.

    Raises
    -------
    ValueError: If the partial string is not found in the string.
    """

    index = string.find(partial_string)

    if index == -1:
        raise ValueError("The partial string is not found in the string.")

    extra_character = string[index + len(partial_string)]
    return extra_character


def smooth_curve(scalars, weight: float = 0.9) -> list:  # Weight between 0 and 1
    """Smooth curves

    Parameters
    ----------
    scalars : list
        A list with scalar values you want to smooth.
    weight : float
        A weight used to scale a smoothed value.

    Returns
    -------
        smoothed list of values.
    """
    last = scalars[0]  # First value in the plot (first timestep)
    smoothed = list()
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point  # Calculate smoothed value
        smoothed.append(smoothed_val)  # Save it
        last = smoothed_val  # Anchor the last smoothed value

    return smoothed


def array2string(array, separator: str = "\t", remove_last: bool = True) -> str:
    """Array to tabular separated

    Parameters
    ----------
    array : numpy array
        A numpy array to covert to tab separated string
    separator : str
        A separator, e.g., '\t', ','.
    remove_last : bool
        Remove last character.

    Return
    ------
        A joined string representation of array.
    """
    if remove_last:
        return "".join([f"{num}{separator}" for num in array])[:-1]
    else:
        return "".join([f"{num}{separator}" for num in array])


def string2array(string: str, return_type: int, separator: str = "\t") -> np.array:
    """Convert tab separated string to numpy array

    Parameters
    ----------
    string : str
        A tab separated string.
    return_type : object
        What data type is being returned, by default np.int.

    Returns
    -------
        A numpy array with the content of the string as int.
    """
    return np.array(string.split(separator)).astype(return_type)


def compute_pca(n_components: int, column: str, df: pd.DataFrame) -> None:
    """Compute PCA

    Parameters
    ----------
    n_components : int
        Number of components.
    column : str
        String in df to use as input for PCA.
    df : obj
        The DataFrame to compute PCA over the specific column.
    """
    pca = PCA(n_components=n_components)
    pca_result = pca.fit_transform(np.array(df[column].values.tolist()))

    for n in range(n_components):
        df[f"PCA-{n} ({column})"] = pca_result[:, n]


def compute_tsne(
    n_components: int,
    perplexity: int,
    column: str,
    df: pd.DataFrame,
    random_state: int = 0,
    n_iter: int = 250,
) -> None:
    """Compute TSNE

    Parameters
    ----------
    n_components : int
        Number of components.
    perplexity : int
        The perplexity to use in the algorithm.
    column : str
        String in df to use as input for PCA.
    df : obj
        The DataFrame to compute PCA over the specific column.
    n_iter : int
        Number of TSNE iterations.
    """
    tsne_result = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        n_iter=n_iter,
    ).fit_transform(np.array(df[column].values.tolist()))

    for n in range(n_components):
        df[f"TSNE-{n} ({column}, p={perplexity})"] = tsne_result[:, n]


def compute_umap(
    n_components: int,
    column: str,
    df: pd.DataFrame,
    init: str = "random",
    random_state: int = 0,
) -> None:
    """Compute UMAP

    Parameters
    ----------
    n_components : int
        Number of components.
    column : str
        String in df to use as input for PCA.
    df : obj
        The DataFrame to compute PCA over the specific column.
    """
    umap_result = UMAP(
        n_components=n_components, init=init, random_state=random_state
    ).fit_transform(np.array(df[column].values.tolist()))

    for n in range(n_components):
        df[f"UMAP-{n} ({column})"] = umap_result[:, n]


def reshape_2d_array(flat_array, shapes):
    """Reshapes a 2D array into independent arrays based on a list of shapes.

    Example:
    ```
    df.loc[:, "Vfs_scaled"] = reshape_2d_array(
    training_dset_scaler.fit_transform(np.vstack(df.Vfs)), shapes
    )
    ```

    Args:
        flat_array: A 2D NumPy array.
        shapes: A list of tuples specifying the desired shapes of the
        independent arrays.

    Returns:
        A list of independent NumPy arrays.

    Raises:
        ValueError: If the total number of elements in the shapes does not match
        the number of elements in the flat array.

    """

    # Flatten the 2D array into a 1D array
    flat_array = flat_array.flatten()

    # Validate the total number of elements
    total_elements = sum(np.prod(shape) for shape in shapes)
    if total_elements != len(flat_array):
        raise ValueError(
            "Total number of elements in shapes does not match the number of elements in the flat array."
        )

    # Reshape the 1D array into independent arrays
    independent_arrays = [
        flat_array[start : start + np.prod(shape)].reshape(shape)
        for start, shape in zip(
            np.cumsum([0] + [np.prod(shape) for shape in shapes[:-1]]), shapes
        )
    ]

    return independent_arrays
