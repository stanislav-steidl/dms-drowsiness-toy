import pytest
import torch

from dms.data import DrowsinessDataset
from dms.synthetic import write_dataset


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    write_dataset(root, n_train=32, n_val=16, n_test=16, seed=1)
    return root


def test_dataset_item_shape_and_dtype(data_root):
    ds = DrowsinessDataset(data_root, split="val")
    image, label = ds[0]
    assert len(ds) == 16
    assert image.shape == (1, 32, 32)
    assert image.dtype == torch.float32
    assert label.dtype == torch.int64
    assert label.item() in (0, 1)


def test_unknown_split_raises(data_root):
    with pytest.raises(ValueError):
        DrowsinessDataset(data_root, split="holdout")


def test_missing_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DrowsinessDataset(tmp_path, split="train")
