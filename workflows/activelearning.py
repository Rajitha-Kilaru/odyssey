# from msilib.schema import Class
# from re import I
import pandas as pd
import numpy as np
import time
import pickle
import os
import logging

from typing import List


class ActiveLearning(object):
    """Active Learning
    Parameters
    ----------
    labeled : list
        List of graphs or objects.
    unlabeled : object
        List of graphs or objects.
    atomistic : bool, optional
        Atomistic similarities?, by default False.
    unlabeled_indices : list
        List of unlabeled indices in dataframe.
    """

    def __init__(
        self,
        labeled: list,
        unlabeled: list,
        atomistic: bool = True,
        unlabeled_indices: List[int] = None,
        pickle_file: str = "labeled.pkl",
    ) -> None:
        if os.path.isfile(pickle_file):
            with open(pickle_file, "rb") as f:
                labeled = pickle.load(f)

        self.labeled = labeled
        self.unlabeled = unlabeled
        self.unlabeled_indices = unlabeled_indices
        self.pickle_file = pickle_file

        self.atomistic = atomistic

    def run(
        self, kernel: object, max_variance: float = 10.0, max_iter: int = None
    ) -> None:
        """Run the ActiveLearning class
        Parameters
        ----------
        kernel : object
            A kernel to measure similarity.
        max_variance : float, optional
            Maximum variance allowed, by default 10.
        max_iter : int, optional
            Maximum number of iterations allowed, by default None.
        """
        # Starting logger object
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        converged = False
        nodal = self.atomistic
        self.labeled_indices = []

        logger.info("Computing diagonal matrix of both labeled and unlabeled data...")
        try:
            self.D = kernel.diag(
                self.labeled + self.unlabeled, nodal=nodal
            )  # Computed once
        except TypeError:
            data = self.labeled + self.unlabeled
            self.D = kernel.diag(np.array(data))  # Computed once

        logger.info("Finished...\n")
        l_indices = []
        u_indices = []

        if self.atomistic:
            _indices = np.cumsum(
                [len(graph.nodes) for graph in self.labeled + self.unlabeled]
            ).tolist()

            for i, index in enumerate(_indices):
                if i == 0:
                    u_indices.append(list(range(0, index)))
                else:
                    u_indices.append(list(range(_indices[i - 1], index)))
            del _indices

        iterations = 0

        while not converged:
            start = time.time()

            iterations += 1
            self.variances = []
            logger.info(f"Iteration: {iterations}")
            logger.info("Labeled data points   : {}.".format(len(self.labeled)))
            logger.info("Unlabeled data points : {}.".format(len(self.unlabeled)))

            try:
                self._rll = kernel(self.labeled, nodal=nodal)
                self._ruu = kernel(self.unlabeled, nodal=nodal)
                self._rlu = kernel(self.labeled, self.unlabeled, nodal=nodal)
            except TypeError:
                self._rll = kernel(self.labeled)
                self._ruu = kernel(self.unlabeled)
                self._rlu = kernel(self.labeled, self.unlabeled)

            #             if len(self.labeled) == 1 and self.atomistic:
            #                 l_indices += u_indices.pop(0)

            if len(l_indices) == 0 and self.atomistic == False:
                l_indices.append(0)
                u_indices = list(range(1, len(self.unlabeled) + 1))

            Dl = np.take(self.D, l_indices) ** -0.5
            #             self.kll = Dl * self._rll * Dl
            self.kll = Dl[None, :] * self._rll * Dl[:, None]
            #             _u_indices = list(itertools.chain.from_iterable(u_indices))
            Du = np.take(self.D, u_indices) ** -0.5
            self.klu = Dl[:, None] * self._rlu * Du[None, :]

            k_inv = np.linalg.pinv(self.kll)

            for u in range(len(u_indices)):
                klu_u = self.klu[None:, u]
                vu = 1.0 - klu_u.T.dot(k_inv).dot(klu_u)
                self.variances.append(vu)

            self.max_var_index = np.argmax(self.variances)  # Activate this for maximum.
            self.current_var = self.variances[self.max_var_index]

            if self.atomistic:
                index_to_search = u_indices[self.max_var_index]

                for index, graph in enumerate(u_indices):
                    if index_to_search in graph:
                        add_to_labeled = self.unlabeled.pop(index)
                        self.labeled.append(add_to_labeled)
                        l_indices += graph
                        u_indices.pop(index)
                        self.labeled_indices.append(index)
                        break
            else:
                self.labeled_indices.append(u_indices[self.max_var_index])
                self.labeled.append(self.unlabeled.pop(self.max_var_index))
                l_indices.append(u_indices.pop(self.max_var_index))

            logger.info(
                "A graph with variance {} has been labeled.".format(self.current_var)
            )

            if len(self.unlabeled) == 0:
                logger.info("There are no more unlabeled data points...")
                break
            elif iterations == max_iter:
                logger.info("Total number of iterations was reached...")
                converged = True

            end = time.time()
            total = end - start
            h, m, s = convert_elapsed_time(total)
            logger.info(f"Iteration time: {h}h, {m}m, {s}s.")

            with open(self.pickle_file, "wb") as f:
                pickle.dump(self.labeled_indices, f)


def convert_elapsed_time(seconds: int):
    """Convert elapsed time in seconds to HH:MM:SS format"""

    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    return int(hours), int(minutes), seconds


class Chemprop(object):
    def __init__(self, dataset, workdir, n_samples=1000, random_state=1) -> None:
        """Chemprop Active learning

        Parameters
        ----------
        dataset : str
            Path with csv file with dataset.
        workdir : str
            Path to working directory.
        n_samples : int
            Number of samples to start the training. Default is 1000.
        random_state : int, optional
            Random state to do sampling, by default 1
        """

        self.workdir = workdir
        self.n_samples = n_samples
        self.random_state = random_state

        self.dataset = pd.read_csv(dataset)

        if os.path.isdir(self.workdir) is False:
            os.mkdir(self.workdir)

    def run(
        self,
        total_iterations,
        arguments,
        n_largest,
        column_name,
        strategy="evidential",
    ):
        for iteration in range(0, total_iterations):
            import chemprop

            # Create datasets
            self.create_datasets(iteration)

            # Create arguments for training
            append = [
                f"--data_path",
                f"{self.labeled_path}",
                f"--save_dir",
                f"{self.workdir}/iteration_{iteration}",
            ]
            _ = arguments.copy()
            _[:0] = append

            # Train the algorithm
            args = chemprop.args.TrainArgs().parse_args(_)
            mean_score, std_score = chemprop.train.cross_validate(
                args=args, train_func=chemprop.train.run_training
            )

            # Make predictions
            checkpoint_dir = f"{self.workdir}/iteration_{iteration}"
            self.predict(checkpoint_dir)

            # Take the most uncertain samples and add them to the labeled set.
            new_data, largest_indices = self.take(n_largest, column_name, strategy)
            self.labeled = pd.concat([self.labeled, new_data], axis=0)

            del args

    def create_datasets(self, iteration):
        if iteration == 0:
            self.labeled = self.dataset.sample(
                n=self.n_samples, random_state=self.random_state
            )

        self.unlabeled = self.dataset[
            ~self.dataset.CAN_SMILES.isin(self.labeled.CAN_SMILES)
        ].reset_index(drop=True)

        self.labeled_path = f"{self.workdir}/{iteration}_labeled.csv"
        self.labeled.to_csv(self.labeled_path, index=False)
        self.unlabeled_path = f"{self.workdir}/{iteration}_unlabeled.csv"
        self.unlabeled.to_csv(self.unlabeled_path, index=False)

    def predict(self, checkpoint_dir):
        import chemprop

        self.preds_path = f"{checkpoint_dir}/predictions.csv"
        arguments = [
            "--test_path",
            self.unlabeled_path,
            "--preds_path",
            self.preds_path,
            "--checkpoint_dir",
            f"{checkpoint_dir}/fold_0/model_0/",
            "--uncertainty_method",
            "evidential_epistemic",
        ]

        args = chemprop.args.PredictArgs().parse_args(arguments)
        preds = chemprop.train.make_predictions(args=args)
        return preds

    def take(self, n, column_name, strategy):
        print(self.preds_path)
        results = pd.read_csv(
            self.preds_path,
        )

        if strategy == "evidential":
            largest_indices = results[column_name].nlargest(n).index

        if strategy == "random":
            largest_indices = results.sample(n=n).index

        new_data = self.unlabeled.take(largest_indices)

        return new_data, largest_indices
