from pathlib import Path

import pytest
import torch
from PIL import Image

from data_setup import ImageFolderDataset, build_eval_transform


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    classes = ["cat", "dog", "fox"]
    images_per_class = 4
    for cls in classes:
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(images_per_class):
            color = (i * 30 % 255, i * 60 % 255, i * 90 % 255)
            Image.new("RGB", (32, 32), color=color).save(cls_dir / f"{i}.jpg")
    (tmp_path / "cat" / "not_an_image.txt").write_text("ignore me")
    return tmp_path


def test_classes_sorted_and_indexed(synthetic_dataset: Path) -> None:
    ds = ImageFolderDataset(str(synthetic_dataset))
    assert ds.classes == ["cat", "dog", "fox"]
    assert ds.class_to_idx == {"cat": 0, "dog": 1, "fox": 2}


def test_length_excludes_non_images(synthetic_dataset: Path) -> None:
    ds = ImageFolderDataset(str(synthetic_dataset))
    assert len(ds) == 12


def test_getitem_without_transform_returns_pil(synthetic_dataset: Path) -> None:
    ds = ImageFolderDataset(str(synthetic_dataset))
    img, label = ds[0]
    assert isinstance(img, Image.Image)
    assert isinstance(label, int)
    assert label == 0


def test_getitem_with_transform_returns_tensor(synthetic_dataset: Path) -> None:
    tfm = build_eval_transform(image_size=16)
    ds = ImageFolderDataset(str(synthetic_dataset), transform=tfm)
    img, label = ds[5]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 16, 16)
    assert 0 <= label < len(ds.classes)


def test_labels_match_directory(synthetic_dataset: Path) -> None:
    ds = ImageFolderDataset(str(synthetic_dataset))
    by_label: dict[int, list[Path]] = {}
    for path, label in ds.samples:
        by_label.setdefault(label, []).append(path)
    for label, paths in by_label.items():
        cls_name = ds.classes[label]
        assert all(p.parent.name == cls_name for p in paths)


def test_missing_root_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        ImageFolderDataset(str(missing))


def test_empty_root_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        ImageFolderDataset(str(tmp_path))
