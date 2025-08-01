import glob
import os
import sys
from pathlib import Path
import re

modules = [
    "/efs/home/muammar.elkhatib/git/workflows/",
]
for m in modules:
    sys.path.append(m)

import pandas as pd
from rdkit import Chem

from chemprop import data, featurizers, models, nn
from workflows.chemprop import ChempropPipeline
from lightning.pytorch.callbacks import ModelCheckpoint


def get_latest_epoch(model_dir):
    ckpt_files = glob.glob(f"{model_dir}/checkpoints/*.ckpt")
    epoch_numbers = []
    for fname in ckpt_files:
        match = re.search(r"epoch=(\d+)", fname)
        if match:
            epoch_numbers.append(int(match.group(1)))
    return max(epoch_numbers) if epoch_numbers else None


def get_predictions_from_model_dir(
    df: pd.DataFrame = None,
    model_dir: str = None,
    smiles_column: str = None,
    target_columns: list[str] = None,
    results_dir: str = None,
    featurizer=None,
    num_workers: int = 0,
):
    SUPPORTED_FEATURIZERS = [
        "SimpleMoleculeMolGraphFeaturizer",
        "V1RDKit2DNormalizedFeaturizer",
    ]
    if featurizer not in SUPPORTED_FEATURIZERS:
        raise ValueError(
            f"Featurizer {featurizer} is not supported. Supported featurizers are: {SUPPORTED_FEATURIZERS}"
        )

    batch_norm = True

    metric_list = [
        nn.metrics.RMSEMetric(),
        nn.metrics.MAEMetric(),
        nn.metrics.R2Metric(),
    ]

    featurizer_func = None
    principal_featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    model = ChempropPipeline(
        df,
        smiles_column,
        target_columns,
        model_dir,
        featurizer=principal_featurizer,
        num_workers=num_workers,
    )

    model_checkpoint = ModelCheckpoint(
        dirpath=None,
        filename=None,
        monitor=None,
        verbose=False,
        save_last=True,
        save_top_k=-1,
        save_weights_only=False,
        mode="min",
        auto_insert_metric_name=True,
        every_n_train_steps=None,
        train_time_interval=None,
        save_on_train_epoch_end=None,
        enable_version_counter=True,
    )

    latest_epoch = get_latest_epoch(model_dir)
    if latest_epoch is None:
        print(f"⚠️ No valid checkpoint found in {model_dir}")
        return

    resume_from_checkpoint = [
        checkpoint
        for checkpoint in sorted(
            glob.glob(f"{model_dir}/checkpoints/*.ckpt"),
            key=os.path.getmtime,
        )
        if f"epoch={latest_epoch}" in checkpoint
    ]

    input_dim = 300

    if featurizer == "V1RDKit2DNormalizedFeaturizer":
        featurizer_func = featurizers.molecule.V1RDKit2DNormalizedFeaturizer()
        smis = df.loc[:, smiles_column].values
        ys = df.loc[:, target_columns].values

        for smi, y in zip(smis, ys):
            print(f"Processing SMILES: {smi} with target: {y}")

        df_moldp = [
            data.MoleculeDatapoint.from_smi(
                smi, y, x_d=featurizer_func(Chem.MolFromSmiles(smi))
            )
            for smi, y in zip(smis, ys)
        ]
        input_dim += df_moldp[0].x_d.shape[0]

    output_transform_custom = nn.UnscaleTransform.from_standard_scaler(model.scaler)

    ffn_custom = nn.RegressionFFN(
        output_transform=output_transform_custom, input_dim=input_dim
    )

    model.build_model(
        batch_norm=batch_norm,
        metric_list=metric_list,
        ffn_custom=ffn_custom,
        output_transform_custom=output_transform_custom,
    )

    model.train(
        max_epochs=latest_epoch,
        callbacks=[model_checkpoint],
        enable_checkpointing=True,
        resume_from_checkpoint=resume_from_checkpoint,
    )

    if featurizer == "V1RDKit2DNormalizedFeaturizer":
        preds = model.predict(
            df,
            smiles_column,
            target_columns,
            featurizer=principal_featurizer,
            test_moldp=df_moldp,
        )
    else:
        preds = model.predict(
            df, smiles_column, target_columns, featurizer=principal_featurizer
        )

    df.loc[:, "predictions"] = preds.cpu().numpy().flatten()

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"{results_dir}/{date}_time_split_test_set.csv")
    df.to_csv(f"{results_dir}/{date}_time_split_test_set.csv", index=False)


if __name__ == "__main__":
    ROOT_DIR = "/efs/home/muammar.elkhatib/Research/ADMET/performance_dashboard/performance_dashboard"

    arguments = {
        "logd": {
            "featurizer": "SimpleMoleculeMolGraphFeaturizer",
            "smiles_column": "CAN_SMILES",
            "target_columns": ["LogD"],
        },
        "logs": {
            "featurizer": "V1RDKit2DNormalizedFeaturizer",
            "smiles_column": "CAN_SMILES",
            "target_columns": ["THERMO_SOL_PH_74 (ug/mL)_log10"],
        },
    }

    for model_dir_name in glob.glob(f"{ROOT_DIR}/models/*"):
        model_name = model_dir_name.split("/")[-1]
        date_folders = sorted(
            [_.split("/")[-1] for _ in glob.glob(f"{model_dir_name}/*")]
        )

        for date in date_folders:
            print(f"📆 Processing model '{model_name}' for date {date}")

            split_path = (
                f"{ROOT_DIR}/data/splits/{model_name}/{date}_time_split_test_set.csv"
            )
            model_dir = f"{model_dir_name}/{date}"
            results_dir = f"{ROOT_DIR}/data/results/{model_name}"

            if not os.path.exists(split_path):
                print(f"⚠️ Split file not found: {split_path}")
                continue

            df = pd.read_csv(split_path)

            get_predictions_from_model_dir(
                df=df,
                model_dir=model_dir,
                results_dir=results_dir,
                **arguments.get(model_name),
            )
