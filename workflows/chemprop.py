import copy
import os

import pandas as pd
import torch
from chemprop import data, featurizers, models, nn
from lightning import pytorch as pl
from tqdm.auto import tqdm


class DeployChemprop(object):
    def __init__(self, workdir):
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
        data,
        gpu=0,
        filename="training.py",
        features=None,
        hyper_opt=False,
        **kwargs,
    ):
        """Create script to run with Chemprop

        Parameters
        ----------
        data : str
            Path with dataset.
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
        """
        self.training_filename = filename
        self.training_data = data

        # Features
        if features is None:
            features = ""
        self.features = features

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
                self.training_data,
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
                "chemprop", 
                "train",
                "--data-path",
                data,
                "--task_type",
                dataset_type,
                "--output-dir",
                save_dir,
                "--metric",
                metric,
                "--split-type",
                split,
                "--split-sizes",
                split_sizes,
                f"--dropout {dropout}",
                f"--ensemble-size {ensemble_size}",
                f"--num-folds {num_folds}",
                f"--message-hidden-dim {hidden_size}",
                f"--ffn-hidden-dim {ffn_hidden_size}",
                f"{features}",
                f"--config-path {config_path}",
                f"--features-path {features_path}"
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
        self, data, gpu=0, filename="predictions.py", **kwargs
    ):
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
            preds_path = f"0{n}_all_datapoints_dedup_{split}_split.test.{metric}.csv"
            preds_path_training = f"0{n}_all_datapoints_dedup_{split}_split.training.{metric}.csv"
        else:
            checkpoint_dir = f"{n}_all_datapoints_dedup_{split}_split.train.{metric}"
            preds_path = f"{n}_all_datapoints_dedup_{split}_split.test.{metric}.csv"
            preds_path_training = f"{n}_all_datapoints_dedup_{split}_split.training.{metric}.csv"

        # We check that the dir exists to compute or skip
        if os.path.isfile(preds_path):
            print(
                "This computation seems to have run before. Check that this is correct. Skipping..."
            )
        else:
            command = [
                "chemprop", 
                "predict",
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
                "chemprop", 
                "predict",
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

            if len(training_features_path ) == 0:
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
        self, data, gpu, config_save_path="optimization", features="", num_iters=50
    ):
        script = f"""#!/usr/bin/env bash

chemprop hpopt \\
        -i {data} \\
        -t {self.dataset_type} \\
        --epochs {num_iters} \\
        --hpopt-save-dir {config_save_path} \\
        --raytune-use-gpu \\
        --raytune-num-samples 30 \\
        --raytune-search-algorithm hyperopt \\
        --search-parameter-keywords all \\
"""

        script = script.rstrip()

        last_element = len(self.extras) - 1

        for index, extra in enumerate(self.extras):
            if last_element != index:
                script += f" {extra} \\"
            else:
                script += f" {extra}"
            script += "\n"

        script = script.rstrip()

        with open(f"{self.workdir}/{config_save_path}.sh", "w") as f:
            f.write(script)


class ChempropPipeline(object):
    def __init__(
        self,
        training_df: pd.DataFrame,
        smiles_column: str,
        target_columns: list[str],
        default_root_dir: str,
        validation_df: pd.DataFrame = None,
        featurizer=None,
        num_workers: int = 0,
        load_only_mode: bool = False,
        training_moldp: list = [],
        validation_moldp: list = [],
        add_h: bool = False,
    ):
        """ChempropPipeline

        Parameters
        ----------
        df : pd.DataFrame
            A dataframe with smiles and targets.
        smiles_column : str
            Name of SMILES column.
        target_columns : list
            List of targets name columns.
        default_root_dir : str
            The root directory to save intermediate training procedure.
        featurizer : chemprop.featurilizers, optional
            A chemprop featurizer, by default None
        num_workers : int, optional
            The number of workers to use, by default 0
        load_only_mode : bool, optional
            Set to True if you intend to load the model from checkpoint files
            and make predictions. Default is False.
        training_moldp : list
            A list of MoleculeDatapoint() for the training set. Default is an
            empty list.
        validation_moldp : list
            A list of MoleculeDatapoint() for the validation set. Default is an
            empty list.
        """

        if load_only_mode is False:
            assert isinstance(
                target_columns, list
            ), f"Please pass target_columns as a list: [str]"

            if featurizer is None:
                print("Please provide a featurizer")

            if len(training_moldp) == 0:
                # Get Smiles and targets
                smis = training_df.loc[:, smiles_column].values
                ys = training_df.loc[:, target_columns].values

                training_moldp = [
                    data.MoleculeDatapoint.from_smi(smi, y, add_h=add_h)
                    for smi, y in tqdm(
                        zip(smis, ys),
                        total=len(smis),
                        desc="Creating MoleculeDatapoint",
                    )
                ]

            training_dset = data.MoleculeDataset(training_moldp, featurizer)
            scaler = training_dset.normalize_targets()

            if validation_df is not None:
                if len(validation_moldp) == 0:
                    smis = validation_df.loc[:, smiles_column].values
                    ys = validation_df.loc[:, target_columns].values

                    validation_moldp = [
                        data.MoleculeDatapoint.from_smi(smi, y, add_h=add_h)
                        for smi, y in tqdm(
                            zip(smis, ys),
                            total=len(smis),
                            desc="Creating MoleculeDatapoint",
                        )
                    ]
                validation_dset = data.MoleculeDataset(validation_moldp, featurizer)
                validation_dset.normalize_targets(scaler)
                validation_loader = data.build_dataloader(
                    validation_dset, num_workers=num_workers
                )
            else:
                validation_dset = None
                validation_loader = None

            # Creation of attributes

            self.scaler = scaler
            self.training_loader = data.build_dataloader(
                training_dset, num_workers=num_workers
            )
            self.validation_loader = validation_loader
            self.default_root_dir = default_root_dir
            self.num_workers = num_workers

    def build_model(
        self,
        batch_norm=True,
        metric_list=[],
        n_models=5,
        mp_custom=None,
        agg_custom=None,
        output_transform_custom=None,
        ffn_custom=None,
    ):
        assert (
            len(metric_list) > 0
        ), f"Please select your list of metrics \n {nn.metrics.MetricRegistry}"
        self.n_models = n_models
        # Model building
        print(nn.agg.AggregationRegistry)
        print(nn.PredictorRegistry)

        self.ensemble = []

        for _ in range(n_models):
            if mp_custom is None:
                mp = nn.BondMessagePassing()
            else:
                mp = copy.deepcopy(mp_custom)

            if agg_custom is None:
                agg = nn.MeanAggregation()
            else:
                agg = copy.deepcopy(agg_custom)

            if output_transform_custom is None:
                output_transform = nn.UnscaleTransform.from_standard_scaler(self.scaler)
            else:
                output_transform = copy.deepcopy(output_transform_custom)

            if ffn_custom is None:
                ffn = nn.RegressionFFN(output_transform=output_transform)
            else:
                ffn = copy.deepcopy(ffn_custom)

            self.ensemble.append(models.MPNN(mp, agg, ffn, batch_norm, metric_list))

    def train(
        self,
        callbacks: list = [],
        max_epochs: int = 50,
        enable_checkpointing: bool = False,
        resume_from_checkpoint: list = [],
    ):
        """Train a Chemprop algorithm

        Parameters
        ----------
        callbacks : list, optional
            Set of options for callback, by default []
        max_epochs : int, optional
            The number of epochs to train algorithm, by default 50
        enable_checkpointing : bool, optional
            If we are saving checkpoints, by default False
        resume_from_checkpoint : list, optional
            If you are retraining, pass a list of paths where the checkpoints
            that we will use to resume training are located, by default [].
            Note that these are pytorch lightning checkpoints. That option
            was deprecated but I left the same name because it is easy to
            understand what it does.
        """
        # Model Train
        self.trainers = []
        for index, model in tqdm(enumerate(self.ensemble), total=self.n_models):
            trainer = pl.Trainer(
                logger=False,
                enable_checkpointing=enable_checkpointing,  # Use `True` if you want to save model checkpoints. The checkpoints will be saved in the `checkpoints` folder.
                enable_progress_bar=True,
                accelerator="auto",
                devices=1,
                max_epochs=max_epochs,  # number of epochs to train for
                default_root_dir=self.default_root_dir,
                callbacks=callbacks,
            )

            if self.validation_loader is None and len(resume_from_checkpoint) == 0:
                trainer.fit(
                    model,
                    self.training_loader,
                )

            if self.validation_loader is None and len(resume_from_checkpoint) > 0:
                print(f"We will retrain with {resume_from_checkpoint}")
                trainer.fit(
                    model,
                    self.training_loader,
                    ckpt_path=resume_from_checkpoint[index],
                )

            if self.validation_loader is not None and len(resume_from_checkpoint) == 0:
                trainer.fit(
                    model,
                    self.training_loader,
                    self.validation_loader,
                )

            if self.validation_loader is not None and len(resume_from_checkpoint) > 0:
                print(f"We will retrain with {resume_from_checkpoint}")
                trainer.fit(
                    model,
                    self.training_loader,
                    self.validation_loader,
                    ckpt_path=resume_from_checkpoint[index],
                )

            self.trainers.append(
                trainer
            )  # Not in their website https://chemprop.readthedocs.io/en/main/tutorial/python/ensembling.html, but I think this is necessary.

    def predict(
        self,
        df,
        smiles_column,
        target_columns,
        featurizer=None,
        test_moldp: list = [],
        return_variance: bool = False,
    ):

        if len(test_moldp) == 0:

            test_smis = df.loc[:, smiles_column].values
            test_ys = df.loc[:, target_columns].values
            test_moldp = [
                data.MoleculeDatapoint.from_smi(smi, y)
                for smi, y in zip(test_smis, test_ys)
            ]

        test_dset = data.MoleculeDataset(test_moldp, featurizer)
        self.test_loader = data.build_dataloader(
            test_dset, num_workers=self.num_workers, shuffle=False
        )

        n_tasks = self.ensemble[0].n_tasks

        with torch.inference_mode():
            if n_tasks >= 2:
                test_preds = [
                    torch.concat(self.trainers[index].predict(model, self.test_loader))
                    for index, model in enumerate(self.ensemble)
                ]
                predictions = torch.stack(test_preds, axis=0).mean(axis=0, keepdim=True)
                variance = torch.stack(test_preds, axis=0).mean(axis=0, keepdim=True)

            else:
                test_preds = [
                    torch.concat(self.trainers[index].predict(model, self.test_loader))
                    for index, model in enumerate(self.ensemble)
                ]
                predictions = torch.concat(test_preds, axis=1).mean(
                    axis=1, keepdim=True
                )
                variance = torch.concat(test_preds, axis=1).var(axis=1, keepdim=True)

        self.predictions = predictions

        if return_variance:
            self.variance = variance
            return predictions, variance

        return predictions
