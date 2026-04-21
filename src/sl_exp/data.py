from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.datasets import load_breast_cancer as sklearn_load_breast_cancer
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms
from PIL import Image

from .runtime import dataloader_kwargs, resolve_runtime_config


_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD = (0.2470, 0.2435, 0.2616)
_CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
_CIFAR100_STD = (0.2675, 0.2565, 0.2761)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(slots=True)
class DatasetBundle:
    dataset_id: str
    train_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]]
    eval_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]]
    label_eval_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]]
    input_shape: tuple[int, ...]
    num_classes: int

    def train_loader(self, batch_size: int, num_workers: int | None = None) -> DataLoader:
        workers = resolve_runtime_config().data_workers if num_workers is None else num_workers
        return DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True, **dataloader_kwargs(workers))

    def eval_loader(self, batch_size: int, num_workers: int | None = None) -> DataLoader:
        workers = resolve_runtime_config().data_workers if num_workers is None else num_workers
        return DataLoader(self.eval_dataset, batch_size=batch_size, shuffle=False, **dataloader_kwargs(workers))

    def label_eval_loader(self, batch_size: int, num_workers: int | None = None) -> DataLoader:
        workers = resolve_runtime_config().data_workers if num_workers is None else num_workers
        return DataLoader(self.label_eval_dataset, batch_size=batch_size, shuffle=False, **dataloader_kwargs(workers))


class TinyImageNetDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: transforms.Compose,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.samples, self.class_to_idx = self._build_index()

    def _build_index(self) -> tuple[list[tuple[Path, int]], dict[str, int]]:
        wnids_path = self.root / 'wnids.txt'
        if not wnids_path.exists():
            raise FileNotFoundError(f'Missing Tiny ImageNet class index file: {wnids_path}')
        wnids = [line.strip() for line in wnids_path.read_text().splitlines() if line.strip()]
        class_to_idx = {wnid: idx for idx, wnid in enumerate(wnids)}

        if self.split == 'train':
            return self._train_samples(class_to_idx), class_to_idx
        if self.split == 'val':
            return self._val_samples(class_to_idx), class_to_idx
        raise ValueError(f'Unsupported Tiny ImageNet split: {self.split}')

    def _train_samples(self, class_to_idx: dict[str, int]) -> list[tuple[Path, int]]:
        samples: list[tuple[Path, int]] = []
        train_root = self.root / 'train'
        for wnid, class_idx in class_to_idx.items():
            image_dir = train_root / wnid / 'images'
            if not image_dir.exists():
                continue
            for image_path in sorted(image_dir.iterdir()):
                if image_path.is_file():
                    samples.append((image_path, class_idx))
        if not samples:
            raise FileNotFoundError(f'No Tiny ImageNet training images found under {train_root}')
        return samples

    def _val_samples(self, class_to_idx: dict[str, int]) -> list[tuple[Path, int]]:
        annotations_path = self.root / 'val' / 'val_annotations.txt'
        image_dir = self.root / 'val' / 'images'
        if not annotations_path.exists():
            raise FileNotFoundError(f'Missing Tiny ImageNet validation annotations: {annotations_path}')
        if not image_dir.exists():
            raise FileNotFoundError(f'Missing Tiny ImageNet validation images directory: {image_dir}')
        samples: list[tuple[Path, int]] = []
        for line in annotations_path.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split('\t')
            image_name, wnid = fields[0], fields[1]
            image_path = image_dir / image_name
            if image_path.exists():
                samples.append((image_path, class_to_idx[wnid]))
        if not samples:
            raise FileNotFoundError(f'No Tiny ImageNet validation samples indexed from {annotations_path}')
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert('RGB')
        x = self.transform(image)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def _default_data_root() -> Path:
    return Path(os.environ.get('SL_DATA_ROOT', 'data')).expanduser()


def _data_mode() -> str:
    return os.environ.get('SL_DATA_MODE', 'real').strip().lower()


def _dataset_fraction() -> float:
    raw = os.environ.get('SL_DATA_FRACTION')
    if raw in {None, ''}:
        return 1.0
    value = float(raw)
    if not (0.0 < value <= 1.0):
        raise ValueError(f'SL_DATA_FRACTION must be in (0, 1], got {value}.')
    return value


def _resolve_label_pool_fraction(base_fraction: float, override: float | None = None) -> float:
    value = override
    if value is None:
        raw = os.environ.get('SL_LABEL_POOL_FRACTION')
        if raw not in {None, ''}:
            value = float(raw)
    if value is None:
        return base_fraction
    if not (0.0 < value <= 1.0):
        raise ValueError(f'label pool fraction must be in (0, 1], got {value}.')
    return max(base_fraction, value)


def _class_conditioned_images(num_samples: int, num_classes: int, channels: int, height: int, width: int, seed: int, noise_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(num_classes, channels, height, width, generator=generator)
    labels = torch.randint(low=0, high=num_classes, size=(num_samples,), generator=generator)
    noise = noise_scale * torch.randn(num_samples, channels, height, width, generator=generator)
    return (prototypes[labels] + noise).float(), labels.long()


def _class_conditioned_tabular(num_samples: int, num_classes: int, features: int, seed: int, noise_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(num_classes, features, generator=generator)
    labels = torch.randint(low=0, high=num_classes, size=(num_samples,), generator=generator)
    noise = noise_scale * torch.randn(num_samples, features, generator=generator)
    x = prototypes[labels] + noise
    x = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)
    return x.float(), labels.long()


def _tensor_dataset(x: torch.Tensor, y: torch.Tensor) -> TensorDataset:
    return TensorDataset(x, y)


def _dataset_labels(dataset: Dataset[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    if isinstance(dataset, TensorDataset):
        return dataset.tensors[1].reshape(-1).long()
    if hasattr(dataset, 'targets'):
        targets = getattr(dataset, 'targets')
        return torch.as_tensor(targets, dtype=torch.long).reshape(-1)
    if hasattr(dataset, 'samples'):
        samples = getattr(dataset, 'samples')
        return torch.tensor([int(label) for _, label in samples], dtype=torch.long)
    raise TypeError(f'Unable to infer labels for dataset type {type(dataset)!r}.')


def _stratified_subset(dataset: Dataset[tuple[torch.Tensor, torch.Tensor]], *, fraction: float, seed: int) -> Dataset[tuple[torch.Tensor, torch.Tensor]]:
    if fraction >= 1.0:
        return dataset
    labels = _dataset_labels(dataset)
    generator = torch.Generator().manual_seed(seed)
    chosen_parts: list[torch.Tensor] = []
    for cls in labels.unique(sorted=True):
        cls_idx = torch.nonzero(labels == cls, as_tuple=False).reshape(-1)
        perm = cls_idx[torch.randperm(cls_idx.numel(), generator=generator)]
        n_keep = max(1, int(round(cls_idx.numel() * fraction)))
        chosen_parts.append(perm[: min(cls_idx.numel(), n_keep)])
    indices = torch.cat(chosen_parts).sort().values.tolist()
    return Subset(dataset, indices)


def build_synthetic_dataset(
    dataset_id: str,
    seed: int,
    train_samples: int = 48,
    eval_samples: int = 16,
    label_pool_fraction: float | None = None,
) -> DatasetBundle:
    del label_pool_fraction
    if dataset_id == 'cifar10':
        x_train, y_train = _class_conditioned_images(train_samples, 10, 3, 32, 32, seed, 0.20)
        x_eval, y_eval = _class_conditioned_images(eval_samples, 10, 3, 32, 32, seed + 1, 0.20)
        eval_ds = _tensor_dataset(x_eval, y_eval)
        return DatasetBundle(dataset_id, _tensor_dataset(x_train, y_train), eval_ds, eval_ds, (3, 32, 32), 10)
    if dataset_id == 'cifar100':
        x_train, y_train = _class_conditioned_images(train_samples, 100, 3, 32, 32, seed, 0.15)
        x_eval, y_eval = _class_conditioned_images(eval_samples, 100, 3, 32, 32, seed + 1, 0.15)
        eval_ds = _tensor_dataset(x_eval, y_eval)
        return DatasetBundle(dataset_id, _tensor_dataset(x_train, y_train), eval_ds, eval_ds, (3, 32, 32), 100)
    if dataset_id == 'tiny_imagenet':
        x_train, y_train = _class_conditioned_images(train_samples, 200, 3, 64, 64, seed, 0.12)
        x_eval, y_eval = _class_conditioned_images(eval_samples, 200, 3, 64, 64, seed + 1, 0.12)
        eval_ds = _tensor_dataset(x_eval, y_eval)
        return DatasetBundle(dataset_id, _tensor_dataset(x_train, y_train), eval_ds, eval_ds, (3, 64, 64), 200)
    if dataset_id == 'breast_cancer':
        x_train, y_train = _class_conditioned_tabular(train_samples, 2, 30, seed, 0.25)
        x_eval, y_eval = _class_conditioned_tabular(eval_samples, 2, 30, seed + 1, 0.25)
        eval_ds = _tensor_dataset(x_eval, y_eval)
        return DatasetBundle(dataset_id, _tensor_dataset(x_train, y_train), eval_ds, eval_ds, (30,), 2)
    raise ValueError(f'Unsupported dataset_id: {dataset_id}')


def _resolve_tiny_imagenet_root(data_root: str | Path | None = None) -> Path:
    override = os.environ.get('SL_TINY_IMAGENET_ROOT')
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    base_root = Path(data_root).expanduser() if data_root is not None else _default_data_root()
    candidates.extend([
        base_root / 'tiny-imagenet-200',
        base_root / 'tiny_imagenet',
        base_root / 'tiny_imagenet' / 'tiny-imagenet-200',
    ])
    for candidate in candidates:
        if (candidate / 'wnids.txt').exists():
            return candidate
    searched = ', '.join(str(path) for path in candidates)
    raise FileNotFoundError(
        'Tiny ImageNet dataset not found. Set SL_TINY_IMAGENET_ROOT or place the extracted '
        f'dataset under one of: {searched}'
    )


def _stratified_split_indices(labels: torch.Tensor, seed: int, train_fraction: float = 0.8) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    labels = labels.reshape(-1).long()
    train_parts: list[torch.Tensor] = []
    eval_parts: list[torch.Tensor] = []
    for cls in labels.unique(sorted=True):
        idx = torch.nonzero(labels == cls, as_tuple=False).reshape(-1)
        perm = idx[torch.randperm(idx.numel(), generator=generator)]
        if perm.numel() == 1:
            train_parts.append(perm)
            continue
        n_train = int(round(perm.numel() * train_fraction))
        n_train = max(1, min(perm.numel() - 1, n_train))
        train_parts.append(perm[:n_train])
        eval_parts.append(perm[n_train:])
    train_idx = torch.cat(train_parts).sort().values
    eval_idx = torch.cat(eval_parts).sort().values if eval_parts else train_idx.clone()
    return train_idx, eval_idx


def build_real_dataset(
    dataset_id: str,
    seed: int,
    data_root: str | Path | None = None,
    label_pool_fraction: float | None = None,
) -> DatasetBundle:
    root = Path(data_root).expanduser() if data_root is not None else _default_data_root()
    root.mkdir(parents=True, exist_ok=True)
    fraction = _dataset_fraction()
    label_fraction = _resolve_label_pool_fraction(fraction, label_pool_fraction)

    if dataset_id == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ])
        train_dataset = datasets.CIFAR10(root=str(root), train=True, download=True, transform=transform)
        eval_dataset = datasets.CIFAR10(root=str(root), train=False, download=True, transform=transform)
        return DatasetBundle(
            dataset_id=dataset_id,
            train_dataset=_stratified_subset(train_dataset, fraction=fraction, seed=seed),
            eval_dataset=_stratified_subset(eval_dataset, fraction=fraction, seed=seed + 10_000),
            label_eval_dataset=_stratified_subset(eval_dataset, fraction=label_fraction, seed=seed + 20_000),
            input_shape=(3, 32, 32),
            num_classes=10,
        )
    if dataset_id == 'cifar100':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR100_MEAN, _CIFAR100_STD),
        ])
        train_dataset = datasets.CIFAR100(root=str(root), train=True, download=True, transform=transform)
        eval_dataset = datasets.CIFAR100(root=str(root), train=False, download=True, transform=transform)
        return DatasetBundle(
            dataset_id=dataset_id,
            train_dataset=_stratified_subset(train_dataset, fraction=fraction, seed=seed),
            eval_dataset=_stratified_subset(eval_dataset, fraction=fraction, seed=seed + 10_000),
            label_eval_dataset=_stratified_subset(eval_dataset, fraction=label_fraction, seed=seed + 20_000),
            input_shape=(3, 32, 32),
            num_classes=100,
        )
    if dataset_id == 'tiny_imagenet':
        tiny_root = _resolve_tiny_imagenet_root(root)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ])
        train_dataset = TinyImageNetDataset(root=tiny_root, split='train', transform=transform)
        eval_dataset = TinyImageNetDataset(root=tiny_root, split='val', transform=transform)
        return DatasetBundle(
            dataset_id=dataset_id,
            train_dataset=_stratified_subset(train_dataset, fraction=fraction, seed=seed),
            eval_dataset=_stratified_subset(eval_dataset, fraction=fraction, seed=seed + 10_000),
            label_eval_dataset=_stratified_subset(eval_dataset, fraction=label_fraction, seed=seed + 20_000),
            input_shape=(3, 64, 64),
            num_classes=200,
        )
    if dataset_id == 'breast_cancer':
        raw = sklearn_load_breast_cancer()
        features = torch.tensor(raw.data, dtype=torch.float32)
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True).clamp_min(1e-6)
        features = (features - mean) / std
        labels = torch.tensor(raw.target, dtype=torch.long)
        train_idx, eval_idx = _stratified_split_indices(labels, seed=seed, train_fraction=0.8)
        train_full = _tensor_dataset(features[train_idx], labels[train_idx])
        eval_full = _tensor_dataset(features[eval_idx], labels[eval_idx])
        return DatasetBundle(
            dataset_id=dataset_id,
            train_dataset=_stratified_subset(train_full, fraction=fraction, seed=seed),
            eval_dataset=_stratified_subset(eval_full, fraction=fraction, seed=seed + 10_000),
            label_eval_dataset=_stratified_subset(eval_full, fraction=label_fraction, seed=seed + 20_000),
            input_shape=(features.shape[1],),
            num_classes=2,
        )
    raise ValueError(f'Unsupported dataset_id: {dataset_id}')


def build_dataset(
    dataset_id: str,
    seed: int,
    data_root: str | Path | None = None,
    label_pool_fraction: float | None = None,
) -> DatasetBundle:
    mode = _data_mode()
    if mode == 'synthetic':
        return build_synthetic_dataset(dataset_id=dataset_id, seed=seed, label_pool_fraction=label_pool_fraction)
    if mode == 'real':
        return build_real_dataset(dataset_id=dataset_id, seed=seed, data_root=data_root, label_pool_fraction=label_pool_fraction)
    raise ValueError(f'Unsupported SL_DATA_MODE: {mode}. Expected one of: real, synthetic')
