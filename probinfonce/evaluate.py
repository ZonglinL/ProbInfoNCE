import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import OPTIMAL, PAIRED, SPLITS
from .data import ImageViews, load_split
from .loss import normalize, similarity
from .model import GeoEncoder


FEATURE_BATCH_SIZE = 32
QUERY_CHUNK = 64


def encode(model, paths, dataset, panorama, device, workers):
    views = ImageViews(paths, dataset, panorama)
    loader = DataLoader(views, batch_size=FEATURE_BATCH_SIZE, num_workers=workers,
                        pin_memory=device.type == "cuda")
    features = torch.empty((len(views), model.backbone.num_features))
    scales = torch.empty((len(views), 1))
    start = 0
    for images in tqdm(loader, desc="Panoramas" if panorama else "Satellite images"):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(images.to(device, non_blocking=True))
        batch_features, batch_scales = normalize(output)
        end = start + len(images)
        features[start:end].copy_(batch_features)
        scales[start:end].copy_(batch_scales)
        start = end
    return features, scales


def score_chunks(queries, references, device):
    references = tuple(tensor.to(device) for tensor in references)
    for start in range(0, len(queries[0]), QUERY_CHUNK):
        end = start + QUERY_CHUNK
        query_chunk = tuple(tensor[start:end].to(device) for tensor in queries)
        yield start, end, similarity(query_chunk, references)


def retrieval_metrics(queries, references, positives, device):
    topk = (1, 5, 10, len(references[0]) // 100)
    counts = torch.zeros(len(topk), dtype=torch.long, device=device)
    hits = torch.zeros((), dtype=torch.long, device=device)
    labels = torch.as_tensor(positives, dtype=torch.long, device=device)
    cutoffs = torch.as_tensor(topk, device=device)
    for start, end, scores in score_chunks(queries, references, device):
        chunk_labels = labels[start:end]
        better = scores > scores.gather(1, chunk_labels[:, :1])
        ranks = better.sum(dim=1)
        counts += (ranks[:, None] < cutoffs).sum(dim=0)
        if labels.shape[1] > 1:
            hits += (ranks == better.gather(1, chunk_labels).sum(dim=1)).sum()
    result = {key: 100 * value / len(positives) for key, value in zip(
        ("R@1", "R@5", "R@10", "R@1%"), counts.tolist()
    )}
    if labels.shape[1] > 1:
        result["Hit Rate"] = 100 * hits.item() / len(positives)
    return result


@torch.inference_mode()
def evaluate(model, queries, gallery, dataset, device, workers, views):
    model.eval()
    references = encode(model, gallery, dataset, False, device, workers)
    positives = [query.positives for query in queries]
    results = {}
    for view in views:
        paths = [query.original if view == "original" else query.edited for query in queries]
        features = encode(model, paths, dataset, True, device, workers)
        results[view] = retrieval_metrics(features, references, positives, device)
    return results


@torch.inference_mode()
def mine_neighbours(model, queries, gallery, dataset, device, workers):
    model.eval()
    primary = [query.positives[0] for query in queries]
    gallery_ids = list(range(len(gallery))) if dataset == "cavgeo" else sorted(set(primary))
    references = encode(model, [gallery[i] for i in gallery_ids], dataset, False, device, workers)
    originals = encode(model, [query.original for query in queries], dataset, True, device, workers)
    neighbours = {}
    count = min(OPTIMAL.neighbour_pool + 1, len(gallery_ids))
    for start, end, scores in score_chunks(originals, references, device):
        for positive, row in zip(primary[start:end], scores.topk(count, dim=1).indices.tolist()):
            neighbours[positive] = [gallery_ids[i] for i in row if gallery_ids[i] != positive][
                :OPTIMAL.neighbour_pool
            ]
    return neighbours


def main():
    parser = argparse.ArgumentParser(description="Evaluate a ProbInfoNCE checkpoint.")
    parser.add_argument("--dataset", choices=SPLITS, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--view", choices=("original", "flux", "both"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.split not in SPLITS[args.dataset]:
        parser.error(f"--split for {args.dataset} must be one of {', '.join(SPLITS[args.dataset])}")
    views = ("original", "flux") if args.dataset in PAIRED else ("original",)
    if args.view and args.view != "both":
        if args.view not in views:
            parser.error("--view flux is available for CAV-Geo and VIGOR")
        views = (args.view,)
    queries, gallery, _ = load_split(args.data_root, args.dataset, args.split)
    device = torch.device(args.device)
    model = GeoEncoder()
    model.load_checkpoint(args.checkpoint)
    results = evaluate(model.to(device), queries, gallery, args.dataset, device, args.workers, views)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
