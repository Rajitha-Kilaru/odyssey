import gpytorch
from odyssey_sklearn.gaussian_process.kernels import TanimotoKernel


class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, likelihood, lengthscale=None, variance=None, kernel=None):
        """Exact Gaussian Process Algorithm

        Parameters
        ----------
        likelihood : likelihood
            Likelihood to model.
        lengthscale : float, optional
            The lenghtscale used for RBF kernel, by default None
        variance : float, optional
            The variance, by default None
        kernel : str, optional
            Kernel to train the algorithm, by default None.
            SUPPORTED_KERNELS = [
                None,
                "rbf",
                "linear",
                "sum_rbf_linear",
                "product_rbf_linear",
                "tanimoto",
                "sum_rbf_tanimoto",
                "product_rbf_tanimoto",
                "sum_linear_tanimoto",
                "product_linear_tanimoto",
                "sum_all",
                "product_all",
            ]
        """
        super().__init__(
            train_inputs=None,
            train_targets=None,
            likelihood=likelihood,
        )

        self.mean_module = gpytorch.means.ConstantMean()
        SUPPORTED_KERNELS = [
            None,  # FIXME
            "rbf",
            "linear",
            "sum_rbf_linear",
            "product_rbf_linear",
            "tanimoto",
            "sum_rbf_tanimoto",
            "product_rbf_tanimoto",
            "sum_linear_tanimoto",
            "product_linear_tanimoto",
            "sum_all",
            "product_all",
        ]

        assert (
            kernel in SUPPORTED_KERNELS
        ), f"Kernel {kernel} is not supported, please use {SUPPORTED_KERNELS}"
        print(f"Using {kernel} kernel")

        if kernel == "rbf":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel()
            )
            if lengthscale is not None:
                self.covar_module.base_kernel.lengthscale = lengthscale
                print(self.covar_module.base_kernel.lengthscale)

        if kernel == "tanimoto":
            self.covar_module = gpytorch.kernels.ScaleKernel(TanimotoKernel())

        if kernel == "linear":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.LinearKernel()
            )
            self.covar_module.base_kernel.variance = variance
            print(self.covar_module.base_kernel.variance)

        if kernel == "sum_rbf_linear":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel() + gpytorch.kernels.LinearKernel()
            )
            self.covar_module.base_kernel.kernels[0].lengthscale = lengthscale
            self.covar_module.base_kernel.kernels[1].variance = variance
            print(
                self.covar_module.base_kernel.kernels[0].lengthscale,
                self.covar_module.base_kernel.kernels[1].variance,
            )

        if kernel == "product_rbf_linear":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel() * gpytorch.kernels.LinearKernel()
            )
            self.covar_module.base_kernel.kernels[0].lengthscale = lengthscale
            self.covar_module.base_kernel.kernels[1].variance = variance
            print(
                self.covar_module.base_kernel.kernels[0].lengthscale,
                self.covar_module.base_kernel.kernels[1].variance,
            )

        if kernel == "sum_rbf_tanimoto":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel() + TanimotoKernel()
            )
            self.covar_module.base_kernel.kernels[0].lengthscale = lengthscale

            print(self.covar_module.base_kernel.kernels[0].lengthscale)

        if kernel == "product_rbf_tanimoto":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel() * TanimotoKernel()
            )
            self.covar_module.base_kernel.kernels[0].lengthscale = lengthscale

            print(self.covar_module.base_kernel.kernels[0].lengthscale)

        if kernel == "sum_linear_tanimoto":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.LinearKernel() + TanimotoKernel()
            )
            self.covar_module.base_kernel.kernels[0].variance

            print(self.covar_module.base_kernel.kernels[0].variance)

        if kernel == "product_linear_tanimoto":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.LinearKernel() * TanimotoKernel()
            )
            self.covar_module.base_kernel.kernels[0].variance,

            print(self.covar_module.base_kernel.kernels[0].lengthscale)

        if kernel == "sum_all":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel()
                + gpytorch.kernels.LinearKernel()
                + TanimotoKernel()
            )
            self.covar_module.base_kernel.kernels[0].lengthscale = lengthscale
            self.covar_module.base_kernel.kernels[1].variance = variance
            print(
                self.covar_module.base_kernel.kernels[0].lengthscale,
                self.covar_module.base_kernel.kernels[1].variance,
            )

        if kernel == "product_all":
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel()
                * gpytorch.kernels.LinearKernel()
                * TanimotoKernel()
            )
            self.covar_module.base_kernel.kernels[0].lengthscale = lengthscale
            self.covar_module.base_kernel.kernels[1].variance = variance
            print(
                self.covar_module.base_kernel.kernels[0].lengthscale,
                self.covar_module.base_kernel.kernels[1].variance,
            )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)

        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
