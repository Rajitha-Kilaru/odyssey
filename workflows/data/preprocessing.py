import numpy as np
from scipy.special import logit, expit
import sys


class lnKaScaler(object):
    def __init__(self):
        """Convert scale fraction unbound to pseud-equilibrium constant

        Notes
        -----
        Code from
        https://bitbucket.org/bveber/chem/src/master/chem/preprocess.py and seen
        on paper Ingle, B. L., Veber, B. C., Nichols, J. W., & Tornero-Velez, R.
        (2016). Informing the Human Plasma Protein Binding of Environmental
        Chemicals by Machine Learning in the Pharmaceutical Space: Applicability
        Domain and Limits of Predictability. Journal of Chemical Information and
        Modeling, 56(11), 2243–2252. https://doi.org/10.1021/acs.jcim.6b00291
        """
        self.description = "Scale fraction unbound to pseudo-equilibrium constant"

    def fit(self, data: np.array):
        return self

    def fit_transform(self, values):
        y_temp = np.array(
            [np.max([0.001, np.min([0.99, sample])]) for sample in values]
        )
        return 0.5 * np.log(y_temp / (1 - y_temp))

    def transform(self, values):
        y_temp = np.array(
            [np.max([0.001, np.min([0.99, sample])]) for sample in values]
        )
        return 0.5 * np.log(y_temp / (1 - y_temp))

    def inverse_transform(self, values):
        return np.exp(2 * values) / (1 + np.exp(2 * values))


class logitScaler(object):
    def __init__(self, eps: float = sys.float_info.epsilon):
        """A logit scaler to use with scikit-learn

        Parameters
        ----------
        eps : float, optional
            epsilon value required to deal with values that cause
            indeterminations with logit function, by default
            sys.float_info.epsilon
        """
        self.description = "Use logit transformation"
        self.eps = eps

    def fit(self, data: np.array):
        return self

    def fit_transform(self, values: np.array, is_percentage: bool = True):
        """fit and transform

        Parameters
        ----------
        values : np.array
            Numpy array with values to be transformed.
        is_percentage : bool, optional
            Whether our data is in percetage and we want to convert to fraction,
            by default True

        Returns
        -------
        logit-transformed values
            Logit.
        """
        if is_percentage:
            # Convert to fraction
            values /= 100
        return logit(values + self.eps)

    def inverse_transform(self, values: np.array, is_fraction: bool = True):
        if is_fraction:
            return expit(values - self.eps) * 100
        else:
            return expit(values - self.eps)
