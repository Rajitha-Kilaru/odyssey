import os


class DeployChemprop(object):
    def __init__(self, workdir: str) -> None:
        """Deploy Chemprop Workflow

        Parameters
        ----------
        workflow : str
            PATH to save the workflow.

        """

        if not os.path.exists(workdir):
            os.makedirs(workdir)

        self.workdir = workdir

    def create_training_script(
        self,
        data: str,
        optimization_data: str = None,
        gpu: int = 0,
        filename: str = "training.py",
        features: str = None,
        hyper_opt: bool = False,
        **kwargs,
    ) -> None:
        """Create script to run with Chemprop

        Parameters
        ----------
        data : str
            Path with dataset.
        optimization_data : str
            Path with dataset to perform optimization. Default is None. If using
            optimization, it will set up data as optimization_data.
        gpu : int
            Integer for the GPU to use. Default is 0.
        filename : str
            Name of the training file.
        features : str
            Features to be added. See example below
                features="--features_generator rdkit_2d_normalized --no_features_scaling"
        hyper_opt : bool
            Are you running hyper parameter optimization?, Default is False.
        extras : list
            A list with extra flags; e.g.: extras=["--no_features_scaling"]
        split_sizes : str
            Set it to '' so that you can pass flags like separate_val_path.
        """
        self.training_filename = filename
        self.training_data = data

        # Features
        if features is None:
            features = ""
        self.features = features
        if optimization_data is None:
            optimization_data = self.training_data

        # Extra flags
        dropout = kwargs.get("dropout", 0)
        split_sizes = kwargs.get("split_sizes", "0.8 0.1 0.1")
        num_folds = kwargs.get("num_folds", 1)
        ensemble_size = kwargs.get("ensemble_size", 1)
        hidden_size = kwargs.get("hidden_size", 300)
        ffn_hidden_size = kwargs.get("ffn_hidden_size", 300)
        multiclass_num_classes = kwargs.get("multiclass_num_classes", 3)
        self.splits = kwargs.get(
            "splits",
            [
                "random",
            ],
        )

        if isinstance(self.splits, list) == False:
            self.splits = [
                self.splits,
            ]

        self.training_features_path = kwargs.get("features_path", "")
        self.extras = kwargs.get("extras", [])
        self.dataset_type = kwargs.get("dataset_type", "regression").lower()
        self.metrics = kwargs.get("metrics", None)

        if self.metrics is None:
            if self.dataset_type == "regression":
                self.metrics = ["rmse", "mae", "mse"]
            elif self.dataset_type == "classification":
                self.metrics = ["auc", "prc-auc"]
            elif self.dataset_type == "multiclass":
                self.metrics = ["cross_entropy", "accuracy"]
        else:
            if isinstance(self.metrics, list) is False:
                raise TypeError("You need to pass a list")

        if isinstance(self.extras, list) is False:
            raise TypeError("You should pass a list of extra flags...")

        # Hyperparameter optimization
        config_path = kwargs.get("config_path", "")
        config_save_path = kwargs.get("config_save_path", "optimization")

        if hyper_opt:
            self.create_hyperparameter_optimization(
                optimization_data,
                gpu,
                features=features,
                config_save_path=config_save_path,
            )

        header = f"""#!/usr/bin/python3
import subprocess
import os.path


data = "{data}"
dataset_type = "{self.dataset_type}"
metrics = {self.metrics}
split_sizes = '{split_sizes}'
gpu = {gpu}
dropout = {dropout}
num_folds = {num_folds}
ensemble_size = {ensemble_size}
hidden_size = {hidden_size}
ffn_hidden_size = {ffn_hidden_size}
features = '{features}'
config_path = '{config_path}'
features_path = '{self.training_features_path}'
extras = {self.extras}
multiclass_num_classes = {multiclass_num_classes}
splits = {self.splits}

        """

        body = """

for n, split in enumerate(splits):
    for metric in metrics:

        if n < 10:
            save_dir = f"0{n}_all_datapoints_dedup_{split}_split.train.{metric}"
        else:
            save_dir = f"{n}_all_datapoints_dedup_{split}_split.train.{metric}"

        # We check that the dir exists to compute or skip
        if os.path.isdir(save_dir):
            print(
                "This computation seems to have run before. Check that this is correct. Skipping..."
            )
        else:
            command = [
                "chemprop_train",
                "--data_path",
                data,
                "--dataset_type",
                dataset_type,
                "--save_dir",
                save_dir,
                "--metric",
                metric,
                "--split_type",
                split,
                f"--gpu {gpu}",
                f"--dropout {dropout}",
                f"--ensemble_size {ensemble_size}",
                f"--num_folds {num_folds}",
                f"--hidden_size {hidden_size}",
                f"--ffn_hidden_size {ffn_hidden_size}",
                f"{features}",
                f"--config_path {config_path}",
                f"--features_path {features_path}"
            ]

            if len(extras) > 0:
                for _ in extras:
                    command.append(_)

            if len(config_path) == 0:
                index = command.index(f"--config_path {config_path}")
                command.pop(index)

            if len(features_path) == 0:
                index = command.index(f"--features_path {features_path}")
                command.pop(index)

            if dataset_type == "multiclass":
                command.append(f"--multiclass_num_classes {multiclass_num_classes}")

            if len(split_sizes) != 0:
                command.append(f"--split_sizes {split_sizes}"),

            command = " ".join(command)

            # Horrible hack but the sizes are difficult to run with subprocess.
            with open(f"{save_dir}.sh", "w") as filetowrite:
                filetowrite.write(command)

            subprocess.call(["bash", f"{save_dir}.sh"])

            filetowrite.close()
        """

        script = header + body

        with open(f"{self.workdir}/{filename}", "w") as f:
            f.write(script)

    def create_prediction_script(
        self,
        data: str,
        gpu: int = 0,
        filename: str = "predictions.py",
        dataset: str = "test",
        **kwargs,
    ) -> None:
        """Create script to run prediction with Chemprop

        Parameters
        ----------
        data : str
            Path with dataset.
        gpu : int
            Integer for the GPU to use. Default is 0.
        filename : str
            Name of the training file.
        """
        EXTRAS_TRAINING_ONLY = [
            "--ensemble_size",
            "--save_smiles_splits",
            "--loss_function",
            "--evidential_regularization",
            "--target_columns",
            "--epochs",
            "--separate_val_path",
            "--separate_test_path",
        ]

        # Remove flags not compatible with predict
        extras = kwargs.get("extras", None)

        if extras is None:
            extras = []

        for extra in self.extras:
            if " " in extra:
                extra_ = extra.split()[0]
            else:
                extra_ = extra

            if extra_ not in EXTRAS_TRAINING_ONLY:
                extras.append(extra)
        self.predictions_filename = filename

        features_path = kwargs.get("features_path", "")

        header = f"""#!/usr/bin/python3
import subprocess
import os.path


test_path = "{data}"
dataset = "{dataset}"
data = "{self.training_data}"
dataset_type = "{self.dataset_type}"
metrics = {self.metrics}
gpu = {gpu}
features = "{self.features}"
features_path = '{features_path}'
training_features_path = '{self.training_features_path}'
extras = {extras}
splits = {self.splits}

"""

        body = """

for n, split in enumerate(splits):
    for metric in metrics:

        if n < 10:
            checkpoint_dir = f"0{n}_all_datapoints_dedup_{split}_split.train.{metric}"
            preds_path = f"0{n}_all_datapoints_dedup_{split}_split.{dataset}.{metric}.csv"
            preds_path_training = f"0{n}_all_datapoints_dedup_{split}_split.training.{metric}.csv"
        else:
            checkpoint_dir = f"{n}_all_datapoints_dedup_{split}_split.train.{metric}"
            preds_path = f"{n}_all_datapoints_dedup_{split}_split.{dataset}.{metric}.csv"
            preds_path_training = f"{n}_all_datapoints_dedup_{split}_split.training.{metric}.csv"

        # We check that the dir exists to compute or skip
        if os.path.isfile(preds_path):
            print(
                "This computation seems to have run before. Check that this is correct. Skipping..."
            )
        else:
            command = [
                "chemprop_predict",
                "--test_path",
                test_path,
                "--checkpoint_dir",
                checkpoint_dir,
                "--preds_path",
                preds_path,
                f"--gpu {gpu}",
                f"{features}",
                f"--features_path {features_path}"
            ]

            if len(extras) > 0:
                for _ in extras:
                    command.append(_)

            if len(features_path) == 0:
                index = command.index(f"--features_path {features_path}")
                command.pop(index)

            command = " ".join(command)

            # Horrible hack but the are difficult to run with subprocess.
            with open(f"{preds_path}.sh", "w") as filetowrite:
                filetowrite.write(command)

            subprocess.call(["bash", f"{preds_path}.sh"])

            filetowrite.close()

        if os.path.isfile(preds_path_training):
            print(
                "This computation seems to have run before. Check that this is correct. Skipping..."
            )
        else:
            command = [
                "chemprop_predict",
                "--test_path",
                data,
                "--checkpoint_dir",
                checkpoint_dir,
                "--preds_path",
                preds_path_training,
                f"--gpu {gpu}",
                f"{features}",
                f"--features_path {training_features_path}"
            ]

            if len(extras) > 0:
                for _ in extras:
                    command.append(_)

            if len(training_features_path) == 0:
                index = command.index(f"--features_path {features_path}")
                command.pop(index)

            command = " ".join(command)

            # Horrible hack but the are difficult to run with subprocess.
            with open(f"{preds_path_training}.sh", "w") as filetowrite:
                filetowrite.write(command)

            subprocess.call(["bash", f"{preds_path_training}.sh"])

            filetowrite.close()
        """

        script = header + body

        with open(f"{self.workdir}/{filename}", "w") as f:
            f.write(script)

    def create_hyperparameter_optimization(
        self,
        data: str,
        gpu: int,
        config_save_path: str = "optimization",
        features: str = "",
        num_iters: int = 50,
    ) -> None:
        script = f"""#!/usr/bin/env bash

chemprop_hyperopt --data_path {data} \
--dataset_type {self.dataset_type} \
--num_iters {num_iters} \
--config_save_path {config_save_path} \
--gpu {gpu} \
--features_generator {features}
"""

        script = script.rstrip()

        for extra in self.extras:
            script += f" {extra} "

        script = script.rstrip()

        with open(f"{self.workdir}/{config_save_path}.sh", "w") as f:
            f.write(script)
