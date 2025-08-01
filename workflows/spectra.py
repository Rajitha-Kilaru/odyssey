import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def extract_uv_vis_aligned(file_path):
    """
    Extracts excitation energies (in nm) and oscillator strengths from a Jaguar output file.
    Pairs them sequentially for aligned output.

    Args:
        file_path (str): Path to the Jaguar output file (.out).

    Returns:
        pd.DataFrame: A DataFrame with columns ['excitation_energy_nm', 'oscillator_strength']
    """
    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    excitation_energy_nm = []
    oscillator_strengths = []

    # Extract all excitation energies in eV, convert to nm
    for line in lines:
        match = re.search(
            r"Excitation energy\s*=\s*[\d.]+\s*hartrees\s+([\d.]+)\s*eV", line
        )
        if match:
            energy_ev = float(match.group(1))
            energy_nm = 1239.84193 / energy_ev
            excitation_energy_nm.append(energy_nm)

    # Extract all oscillator strengths
    for line in lines:
        match = re.search(r"Oscillator strength, f=\s*([\d.]+)", line)
        if match:
            oscillator_strengths.append(float(match.group(1)))

    # Align lists (in case there's a mismatch in number of entries)
    min_len = min(len(excitation_energy_nm), len(oscillator_strengths))
    excitation_energy_nm = excitation_energy_nm[:min_len]
    oscillator_strengths = oscillator_strengths[:min_len]

    # Create DataFrame
    df = pd.DataFrame(
        {
            "excitation_energy_nm": excitation_energy_nm,
            "oscillator_strength": oscillator_strengths,
        }
    )

    return df.sort_values(by="excitation_energy_nm").reset_index(drop=True)


def plot_uv_vis_multiple_spectra(
    dfs, labels=None, colors=None, sort_n_strongest=None, xlim=(200, 800)
):
    """
    Plots multiple UV-Vis spectra from a list of DataFrames.

    Args:
        dfs (list of pd.DataFrame): List of DataFrames with 'excitation_energy_nm' and 'oscillator_strength'.
        labels (list of str): Optional labels for each dataset (used in legend).
        colors (list of str): Optional color codes for each spectrum.

    """

    if isinstance(dfs, pd.DataFrame):

        dfs = [dfs]
    sns.set(style="whitegrid")
    plt.figure(figsize=(10, 6))

    for idx, df in enumerate(dfs):

        if sort_n_strongest is not None:
            # Sort by oscillator strength and take the top N strongest
            df = df.sort_values(by="oscillator_strength", ascending=False).head(
                sort_n_strongest
            )
            print(df)

        # Determine color and label
        color = colors[idx] if colors and idx < len(colors) else None
        label = labels[idx] if labels and idx < len(labels) else f"Spectrum {idx + 1}"

        for i in range(len(df)):
            x = df["excitation_energy_nm"].iloc[i]
            y = df["oscillator_strength"].iloc[i]
            plt.vlines(
                x, 0, y, color=color, label=label if i == 0 else "", linewidth=1.5
            )

    plt.xlabel("Excitation Energy (nm)", fontsize=12)
    plt.ylabel("Oscillator Strength (f)", fontsize=12)
    plt.title("UV-Vis Spectra (Comparison)", fontsize=14)
    # plt.gca().invert_xaxis()
    plt.xlim(xlim)  # Adjust x-axis limits as needed
    plt.legend()
    plt.tight_layout()
    plt.show()


def gaussian_broaden(x_sticks, y_sticks, x_range, fwhm=10, normalize=True):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    y = np.zeros_like(x_range)
    for x0, intensity in zip(x_sticks, y_sticks):
        y += intensity * np.exp(-0.5 * ((x_range - x0) / sigma) ** 2)
    if normalize and y.max() > 0:
        y = y / y.max()
    return y


def plot_uv_vis_single_spectrum(
    wavelength_nm: np.ndarray,
    oscillator_strength: np.ndarray,
    figsize: tuple = (10, 4),
    uvvis_grid: np.ndarray = np.linspace(150, 800, 3000),
    xlim: tuple = (150, 800),
    title: str = "Simulated UV-VIS Spectrum",
    wavelength_nm_reference: np.ndarray = None,
    oscillator_strength_reference: np.ndarray = None,
    fwhm: float = 25,
    normalize: bool = False,
    sticks: bool = True,
    reference_name: str = None,
):
    """Plots a UV-VIS spectrum (stick + Gaussian broadened).

    If reference arrays are given, plots them too.  If normalize is True, all
    intensities are scaled so the highest peak in each spectrum is 1.

    Parameters
    ----------
    wavelength_nm : np.ndarray
        Wavelength of UV-Vis of interest.
    oscillator_strength : np.ndarray
        Oscillator strengths of UV-Vis of interest.
    figsize : tuple, optional
        Size of the figure, by default (10, 4)
    uvvis_grid : np.ndarray, optional
        X-axis limits grid, by default np.linspace(150, 800, 3000)
    xlim : tuple, optional
        X-axis limit, by default (150, 800)
    title : str, optional
        Figure title, by default "Simulated UV-VIS Spectrum"
    wavelength_nm_reference : np.ndarray, optional
        Wavelenght of reference UV-Vis, by default None
    oscillator_strength_reference : np.ndarray, optional
        Oscillator strenghts of reference UV-Vis, by default None
    fwhm : float, optional
        Full Width at Half Maximum, in the context of spectra (like UV-Vis, IR),
        FWHM tells you how broad or narrow each spectral peak is., by default 25
    normalize : bool, optional
        Whether we are normalizing Y-axis, by default False
    sticks : bool, optional
        Plot stick plots, by default True
    reference_name : str, optional
        Name for reference UV-Vis line, by default None
    """

    plt.figure(figsize=figsize)

    # Optionally normalize intensities
    osc = (
        oscillator_strength / oscillator_strength.max()
        if normalize
        else oscillator_strength
    )
    osc_ref = (
        oscillator_strength_reference / oscillator_strength.max()
        if (normalize and oscillator_strength_reference is not None)
        else oscillator_strength_reference
    )

    # Plot target sticks
    if sticks:
        plt.stem(
            wavelength_nm,
            osc,
            basefmt=" ",
            markerfmt="C0o",
            linefmt="C0-",
            label="Stick spectrum",
        )

    # Plot reference sticks if provided
    if wavelength_nm_reference is not None and osc_ref is not None:
        if sticks:
            plt.stem(
                wavelength_nm_reference,
                osc_ref,
                basefmt=" ",
                markerfmt="g^",
                linefmt="g--",
                label="Reference sticks",
            )

    # Plot Gaussian broadened target
    uvvis_broadened = gaussian_broaden(
        wavelength_nm, osc, uvvis_grid, fwhm=fwhm, normalize=False
    )
    plt.plot(
        uvvis_grid,
        uvvis_broadened,
        "r-",
        label=f"Gaussian broadened (FWHM={fwhm} nm)",
    )

    # Plot Gaussian broadened reference if provided
    if wavelength_nm_reference is not None and osc_ref is not None:
        if reference_name is None:
            reference_name = ""
        uvvis_broadened_ref = gaussian_broaden(
            wavelength_nm_reference, osc_ref, uvvis_grid, fwhm=fwhm, normalize=False
        )
        plt.plot(
            uvvis_grid,
            uvvis_broadened_ref,
            "g-",
            label=f"Reference {reference_name} broadened",
        )

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Oscillator Strength (f)" + (" (normalized)" if normalize else ""))
    plt.title(title)
    plt.legend()
    plt.xlim(xlim)
    plt.show()
