#!/usr/bin/env python
"""Run the test step on an already-trained checkpoint.

Equivalent to the `trainer.test(model, datamodule=nudata)` call at the end of
external/nugraph/scripts/train.py, without retraining.

    python scripts/test_checkpoint.py --checkpoint <file.ckpt> --name <tag> \
        [--data-path ...] [--shuffle random] [--no-hit-pos] [--limit_test_batches N]

Model settings (heads, in_features, use_optical, ...) come from the checkpoint.
Data-module settings must match training (use the same --shuffle/--featext/
--no-hit-pos/--balance-frac you trained with).
"""

import argparse
import json
import os
import pathlib

import torch

torch.multiprocessing.set_sharing_strategy("file_system")
torch.set_float32_matmul_precision("high")

import nugraph as ng  # noqa: E402
import pytorch_lightning as pl  # noqa: E402

Data = ng.data.H5DataModule
Model = ng.models.NuGraph3

DEFAULT_DATA = (
    "/net/spaces/clinic/fermi2526/data/" "nugraph3-dsi.optical.fix.renamed.gnn.h5"
)


def main() -> None:
    """Load the checkpoint and run the test step."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", required=True, help="tag for the output dir")
    parser.add_argument("--device", type=int, default=0)
    parser = Data.add_data_args(parser)
    parser.set_defaults(data_path=DEFAULT_DATA, shuffle="random")
    args = parser.parse_args()

    torch.manual_seed(1)
    nudata = Data(
        args.data_path,
        batch_size=args.batch_size,
        model=Model,
        shuffle=args.shuffle,
        balance_frac=args.balance_frac,
        num_workers=args.num_workers,
        featext=args.featext,
        hit_position=not args.no_hit_pos,
    )
    model = Model.load_from_checkpoint(args.checkpoint)

    out = pathlib.Path(os.environ.get("NUGRAPH_LOG", ".")) / "test" / args.name
    out.mkdir(parents=True, exist_ok=True)
    accelerator, devices = ng.util.configure_device(args.device)
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        default_root_dir=str(out),
        limit_test_batches=args.limit_test_batches,
        logger=pl.loggers.TensorBoardLogger(
            save_dir=str(out), name="tb", default_hp_metric=False
        ),
    )
    res = trainer.test(model, datamodule=nudata)
    (out / "test_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
