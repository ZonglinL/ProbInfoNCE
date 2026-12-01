import csv
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from scipy.io import loadmat
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from .config import OPTIMAL, PAIRED


NA_CITIES = ("Chicago", "NewYork", "SanFrancisco", "Seattle", "Vancouver")
OTHER_CITIES = ("Johannesburg", "London", "Rio", "Sydney", "Taipei", "Tokyo")
CV_PANORAMA_RATIO = 224 / 1232


@dataclass(frozen=True)
class Query:
    original: Path
    positives: tuple[int, ...]
    edited: Path | None = None


def paired_split(root, dataset, split, train):
    if dataset == "cavgeo":
        train_cities, test_cities = OTHER_CITIES, NA_CITIES
        same_cities = test_cities + train_cities
    else:
        train_cities, test_cities = ("NewYork", "Seattle"), ("Chicago", "SanFrancisco")
        same_cities = NA_CITIES[:-1]
    cities = same_cities if split == "same" else (train_cities if train else test_cities)
    gallery, queries = [], []
    for city in cities:
        split_dir = root / "splits" / city
        satellite_ids = {}
        for line in (split_dir / "satellite_list.txt").read_text().splitlines():
            name = line.strip()
            if name:
                satellite_ids[name] = len(gallery)
                gallery.append(root / city / "satellite" / name)
        partition = "train" if train else "test"
        labels = "pano_label_balanced.txt" if split == "cross" else f"same_area_balanced_{partition}.txt"
        with (split_dir / labels).open() as stream:
            for line in stream:
                row = line.split()
                if row:
                    positives = tuple(satellite_ids[row[column]] for column in (1, 4, 7, 10))
                    queries.append(Query(root / city / "panorama" / row[0], positives,
                                         root / city / "augmented" / row[0]))
    return queries, gallery


def cvact_split(root, split, train):
    if split == "test" and not train:
        folder = root / "ANU_data_test"
        queries = {path.name.removesuffix("_grdView.jpg")
                   for path in (folder / "streetview").glob("*_grdView.jpg")}
        references = {path.name.removesuffix("_satView_polish.jpg")
                      for path in (folder / "satview_polish").glob("*_satView_polish.jpg")}
        ids = sorted(queries & references)
        coordinates = None
    else:
        folder = root / "ANU_data_small"
        metadata = loadmat(root / "ACT_data.mat")
        fold = "trainSet" if train else "valSet"
        indices = np.asarray(metadata[fold][0][0][1]).reshape(-1) - 1
        ids = [str(item).strip() for item in metadata["panoIds"].reshape(-1)[indices]]
        coordinates = metadata["utm"][indices, :2] if train else None

    image_pairs = [(folder / "streetview" / f"{name}_grdView.jpg",
                    folder / "satview_polish" / f"{name}_satView_polish.jpg") for name in ids]
    available = [i for i, (query, ref) in enumerate(image_pairs)
                 if query.is_file() and ref.is_file()]
    if len(available) != len(image_pairs):
        warnings.warn(f"Skipping {len(image_pairs) - len(available)} missing CVACT image pairs")
    queries = [Query(image_pairs[i][0], (index,)) for index, i in enumerate(available)]
    gallery = [image_pairs[i][1] for i in available]
    return queries, gallery, coordinates[available] if coordinates is not None else None


def cvusa_split(root, train):
    split = "train" if train else "val"
    queries, gallery, ids = [], [], []
    with (root / "splits" / f"{split}-19zl.csv").open(newline="") as stream:
        for reference, panorama, *_ in csv.reader(stream):
            queries.append(Query(root / panorama, (len(gallery),)))
            gallery.append(root / reference)
            ids.append(int(Path(reference).stem))
    return queries, gallery, ids


def load_split(root, dataset, split, train=False):
    if dataset in PAIRED:
        queries, gallery = paired_split(root, dataset, split, train)
        locations = None
    elif dataset == "cvact":
        queries, gallery, locations = cvact_split(root, split, train)
    else:
        queries, gallery, locations = cvusa_split(root, train)
    if not queries or not gallery:
        raise ValueError(f"No image pairs for {dataset} {split} under {root}")
    return queries, gallery, locations


def geographic_neighbours(root, dataset, split, locations):
    if dataset in PAIRED:
        with (root / f"gps_dict_{split}.pkl").open("rb") as stream:
            neighbours = pickle.load(stream)
        return {int(reference): [int(index) for index in nearby]
                for reference, nearby in neighbours.items()}
    if dataset == "cvusa":
        metadata = root / "split_locations" / "all.csv"
        if not metadata.is_file():
            metadata = root / "splits" / "all.csv"
        table = np.loadtxt(metadata, delimiter=",", usecols=(2, 3))
        # Preserve the benchmark's haversine input convention for neighbour selection.
        latitude, longitude = table[np.asarray(locations) - 1].T
        locations = np.column_stack((np.cos(latitude) * np.cos(longitude),
                                     np.cos(latitude) * np.sin(longitude), np.sin(latitude)))
    _, indices = cKDTree(locations).query(locations, k=min(len(locations), OPTIMAL.neighbour_pool + 1))
    return {i: [int(index) for index in row if index != i]
            for i, row in enumerate(np.atleast_2d(indices).reshape(len(locations), -1))}


def center_crop_panorama(image):
    height, width = image.shape[:2]
    target = min(height, max(1, round(width * CV_PANORAMA_RATIO)))
    top = (height - target) // 2
    return image[top:top + target]


def read_image(path, dataset, panorama):
    if dataset == "cavgeo":
        with Image.open(path) as source:
            image = source.convert("RGB")
            return np.asarray(image.resize((768 if panorama else 384, 384), Image.Resampling.BILINEAR))
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if panorama and dataset in {"cvact", "cvusa"}:
        return center_crop_panorama(image)
    return image


def image_transform(dataset, panorama, train=False):
    height = round(768 * CV_PANORAMA_RATIO) if panorama and dataset not in PAIRED else 384
    width = 768 if panorama else 384
    steps = []
    if train:
        steps.append(A.ImageCompression(quality_range=(90, 100), p=0.5))
    if dataset != "cavgeo":
        steps.append(A.Resize(height, width, interpolation=cv2.INTER_LINEAR_EXACT))
    if train:
        steps.extend([
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, p=0.5),
            A.OneOf([A.AdvancedBlur(p=1), A.Sharpen(p=1)], p=0.3),
            A.OneOf([
                A.GridDropout(ratio=0.5 if panorama else 0.4, p=1),
                A.CoarseDropout(
                    num_holes_range=(10, 25),
                    hole_height_range=(int(0.1 * height), int(0.2 * height)),
                    hole_width_range=(int(0.1 * height), int(0.2 * height)),
                    p=1,
                ),
            ], p=0.3),
        ])
    return A.Compose([*steps, A.Normalize(), ToTensorV2()])


class ImageViews(Dataset):
    def __init__(self, paths, dataset, panorama):
        self.paths = paths
        self.dataset = dataset
        self.panorama = panorama
        self.transform = image_transform(dataset, panorama)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = read_image(self.paths[index], self.dataset, self.panorama)
        return self.transform(image=image)["image"]


class TrainingPairs(Dataset):
    def __init__(self, queries, gallery, dataset, seed):
        self.queries, self.gallery = queries, gallery
        self.dataset, self.seed, self.epoch = dataset, seed, 0
        self.query_transform = image_transform(dataset, panorama=True, train=True)
        self.gallery_transform = image_transform(dataset, panorama=False, train=True)

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, index):
        query = self.queries[index]
        paths = [self.gallery[query.positives[0]], query.original]
        if query.edited is not None:
            paths.append(query.edited)
        rng = np.random.default_rng([self.seed, self.epoch, index])
        flip, rotate = rng.random(2) < (0.5, 0.75)
        rotation = int(rng.integers(1, 4)) if rotate else 0
        images = []
        for view, path in enumerate(paths):
            panorama = view > 0
            image = read_image(path, self.dataset, panorama)
            if flip:
                image = np.ascontiguousarray(image[:, ::-1])
            transform = self.query_transform if panorama else self.gallery_transform
            transform.set_random_seed(int(rng.integers(2**32)))
            tensor = transform(image=image)["image"]
            if rotation:
                tensor = (torch.roll(tensor, -(tensor.shape[-1] // 4) * rotation, dims=-1)
                          if panorama else torch.rot90(tensor, rotation, dims=(-2, -1)))
            images.append(tensor)
        return tuple(images)
