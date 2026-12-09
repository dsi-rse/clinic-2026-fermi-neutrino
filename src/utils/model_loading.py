"""Load a trained NuGraph3 checkpoint and run it on single events.

These helpers back ``notebooks/plot_knn5.ipynb``.

Typical use in a notebook::

    from utils import model_loading as ml
    model, nudata = ml.load_model_and_data(ckpt, Model, Data, DATA_PATH, nudata)
    ml.predict(model, data)
"""

from pathlib import Path

FEATEXT_EXTRA = 4  # extra hit features added by the data module's ``featext`` option
DROPPED_KEYS = (
    "ox",
    "of",
)  # hidden encoder features pynuml mistakes for decoder output


def load_checkpoint(ckpt: str, model_cls: type) -> object | None:
    """Load a checkpoint on the CPU and freeze it.

    Args:
        ckpt: Path to the ``.ckpt`` file; an empty string means "no model".
        model_cls: The NuGraph model class, e.g. ``ng.models.NuGraph3``.

    Returns:
        The frozen model, or None if the file is missing or was trained with a
        different architecture than the code in this repository.
    """
    if not ckpt or not Path(ckpt).exists():
        print(
            f"Checkpoint not found: {ckpt!r}. Set NUGRAPH_CKPT or edit DEFAULT_CKPT to enable predictions."
        )
        return None
    try:
        # strict=False only tolerates missing/unexpected keys, not shape mismatches
        model = model_cls.load_from_checkpoint(ckpt, map_location="cpu", strict=False)
    except RuntimeError as err:
        print(
            f"Could not load {ckpt} with the current NuGraph3 code (architecture mismatch):\n"
            f"{str(err).splitlines()[0]}\n"
            "Point NUGRAPH_CKPT at a checkpoint trained with this code. "
            "Continuing without a model (no predictions)."
        )
        return None
    model.freeze()
    return model


def load_model_and_data(
    ckpt: str, model_cls: type, data_cls: type, data_path: str, nudata: object
) -> tuple[object | None, object]:
    """Load the checkpoint and make the data module match its input features.

    Args:
        ckpt: Path to the checkpoint file.
        model_cls: The NuGraph model class.
        data_cls: The NuGraph data module class.
        data_path: Path to the HDF5 dataset.
        nudata: The data module already built for the notebook.

    Returns:
        The model (or None) and the data module, rebuilt with ``featext=True``
        when the checkpoint expects four more hit features than the data has.
    """
    model = load_checkpoint(ckpt, model_cls)
    if model is None:
        return None, nudata
    expected = int(
        getattr(model, "in_features", 0) or model.hparams.get("in_features", 0) or 0
    )
    sample = nudata.train_dataset[0]["hit"].x.size(1)
    if expected and sample != expected:
        if sample + FEATEXT_EXTRA == expected:
            print(
                f"Rebuilding data module with featext=True ({sample} -> {expected} features)"
            )
            nudata = data_cls(
                model=model_cls, data_path=data_path, num_workers=0, featext=True
            )
        else:
            print(
                f"Warning: checkpoint expects {expected} input features, but data has {sample}."
            )
    return model, nudata


def predict(model: object | None, graph: object) -> None:
    """Run the model on one graph in place; do nothing if there is no model.

    NuGraph3 has no ``.step()``: ``predict_step`` writes ``x_semantic`` and
    ``x_filter`` onto ``graph["hit"]``.

    Args:
        model: The loaded model, or None.
        graph: One NuGraph3 event graph, modified in place.
    """
    if model is None:
        return
    model.predict_step(graph)
    for key in DROPPED_KEYS:
        graph["hit"].pop(key, None)
