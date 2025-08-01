from rdkit import DataStructs
import numpy as np
from sklearn.gaussian_process.kernels import Kernel

try:  # FIXME I know, this is ugly, but just for now...
    import graphdot.microkernel as uX
    from graphdot.kernel.fix import Normalization
    from graphdot.kernel.marginalized import MarginalizedGraphKernel
    from graphdot.kernel.marginalized.starting_probability import Uniform
except ModuleNotFoundError:
    pass


def graph_kernel(version: str) -> object:
    """Create Graphdot kernel object

    Parameters
    ----------
    version : str
        Type of kernel supported. Options are: 'STD', 'XL'.

    Returns
    -------
    graphdot.kernel
        A greaphdot kernel.
    """
    if version == "STD":
        kernel = Normalization(
            MarginalizedGraphKernel(
                node_kernel=uX.Additive(
                    atomic_number=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.8, (0.1, 0.9)),
                    charge=uX.Constant(0.5, (0.01, 10.0)) * uX.SquareExponential(1.0),
                    hcount=uX.Constant(0.5, (0.01, 10.0)) * uX.SquareExponential(1.0),
                    ring_list=uX.Constant(0.5, (0.01, 100.0))
                    * uX.Convolution(uX.KroneckerDelta(0.5, (0.1, 0.9))),
                ).normalized,
                edge_kernel=uX.Additive(
                    aromatic=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.5, (0.1, 0.9)),
                    order=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.8, (0.1, 0.9)),
                ).normalized,
                p=Uniform(1.0, p_bounds="fixed"),
                q=0.05,
            )
        )
    if version == "XL":
        kernel = Normalization(
            MarginalizedGraphKernel(
                node_kernel=uX.Additive(
                    aromatic=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.5, (0.1, 0.9)),
                    atomic_number=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.8, (0.1, 0.9)),
                    charge=uX.Constant(0.5, (0.01, 10.0)) * uX.SquareExponential(1.0),
                    chiral=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.5, (0.1, 0.9)),
                    hcount=uX.Constant(0.5, (0.01, 10.0)) * uX.SquareExponential(1.0),
                    hybridization=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.5, (0.1, 0.9)),
                    ring_list=uX.Constant(0.5, (0.01, 10.0))
                    * uX.Convolution(uX.KroneckerDelta(0.5, (0.1, 0.9))),
                ).normalized,
                edge_kernel=uX.Additive(
                    aromatic=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.5, (0.1, 0.9)),
                    conjugated=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.5, (0.1, 0.9)),
                    order=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.8, (0.1, 0.9)),
                    ring_stereo=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.8, (0.1, 0.9)),
                    stereo=uX.Constant(0.5, (0.01, 10.0))
                    * uX.KroneckerDelta(0.8, (0.1, 0.9)),
                ).normalized,
                p=Uniform(1.0, p_bounds="fixed"),
                q=0.05,
            )
        )
    return kernel


class TanimotoKernel(Kernel):
    def __init__(self, morgan_bits: bool = True):
        # logger = logging.getLogger()
        # logger.info("Initializing Tanimoto kernel...")
        self.morgan_bits = morgan_bits

    def __call__(
        self, X: list, Y: list = None, eval_gradient: bool = False
    ) -> np.array:

        if Y is None:
            Y = X

        if self.morgan_bits:
            sim = []

            for n in range(len(X)):
                s = np.array(DataStructs.BulkTanimotoSimilarity(X[n], Y))
                sim.append(s)

            similarity_matrix = np.stack(sim)

        else:
            if isinstance(X, list):
                X = np.stack(X)
            if isinstance(Y, list):
                Y = np.stack(Y)
            norm_1 = (X**2).sum(axis=1).reshape(X.shape[0], 1)
            norm_2 = (Y**2).sum(axis=1).reshape(Y.shape[0], 1)
            prod = X.dot(Y.T)

            similarity_matrix = prod / (norm_1 + norm_2.T - prod)

        return similarity_matrix

    def diag(self, X):
        return np.ones_like(X)

    def is_stationary(self):
        return True
