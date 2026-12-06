"""FLEURS dataset module for the OWSM fine-tuning recipe.

ESPnet3 loads this package from ``${recipe_dir}/dataset`` when a dataset entry
in the config has no ``data_src``. It looks up the two names below literally:
``Dataset`` is built with each entry's ``data_src_args`` and ``DatasetBuilder``
is used by the ``create_dataset`` stage.
"""

from .builder import FLEURSBuilder as DatasetBuilder
from .dataset import FLEURSDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
