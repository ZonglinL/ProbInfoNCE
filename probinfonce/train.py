import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import OPTIMAL, SPLITS, batch_size
from .data import TrainingPairs, geographic_neighbours, load_split
from .evaluate import evaluate, mine_neighbours
from .loss import prob_info_nce
from .model import GeoEncoder
from .sampling import reference_unique_batches


def learning_rate(progress):
    if progress < OPTIMAL.warmup_epochs:
        return OPTIMAL.learning_rate * progress / OPTIMAL.warmup_epochs
    fraction = (progress - OPTIMAL.warmup_epochs) / (OPTIMAL.epochs - OPTIMAL.warmup_epochs)
    return 0.5 * OPTIMAL.learning_rate * (1 + math.cos(math.pi * fraction))


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total = torch.zeros((), device=device)
    for step, images in enumerate(tqdm(loader, desc=f"Epoch {epoch}/{OPTIMAL.epochs}")):
        rate = learning_rate(epoch - 1 + step / len(loader))
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            reference, original, *edited = [model(image.to(device, non_blocking=True)) for image in images]
        loss = prob_info_nce(original, reference, edited[0] if edited else None)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), 100.0)
        optimizer.step()
        total += loss.detach()
    return (total / len(loader)).item()


def train(args):
    device = torch.device(args.device)
    cv2.setNumThreads(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    final = args.output / "final.pt"
    best = args.output / "best.pt"
    if not args.resume and any(path.exists() for path in (latest, final, best)):
        raise FileExistsError(f"Run already exists in {args.output}. Use --resume or another --output.")
    if args.resume and not latest.is_file():
        raise FileNotFoundError(latest)

    queries, gallery, locations = load_split(args.data_root, args.dataset, args.split, train=True)
    validation = load_split(args.data_root, args.dataset, args.split)[:2] if args.dataset == "cavgeo" else None
    pairs = TrainingPairs(queries, gallery, args.dataset, args.seed)
    model = GeoEncoder(args.init, pretrained=args.init is None and not args.resume).to(device)
    model.backbone.set_grad_checkpointing(enable=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=OPTIMAL.learning_rate, weight_decay=OPTIMAL.weight_decay)
    run = (args.dataset, args.split, args.seed)
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["run"] != run:
            raise ValueError("--resume requires the original dataset, split and seed")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, neighbours, best_score = state["epoch"] + 1, state["neighbours"], state["best_score"]
        del state
    else:
        neighbours = geographic_neighbours(args.data_root, args.dataset, args.split, locations)
        first_epoch, best_score = 1, -math.inf

    for epoch in range(first_epoch, OPTIMAL.epochs + 1):
        pairs.epoch = epoch - 1
        batches = reference_unique_batches(queries, batch_size(args.dataset), args.seed + pairs.epoch, neighbours)
        loader = DataLoader(pairs, batch_sampler=batches, num_workers=args.workers,
                            pin_memory=device.type == "cuda",
                            prefetch_factor=1 if args.workers else None)
        loss = train_epoch(model, loader, optimizer, device, epoch)
        metrics = {"epoch": epoch, "loss": loss, "batches": len(loader)}
        if epoch % OPTIMAL.mining_interval == 0:
            if validation is not None:
                results = evaluate(model, *validation, args.dataset, device, args.workers, ("original", "flux"))
                metrics.update(results)
                score = sum(view["R@1"] for view in results.values())
                if score > best_score:
                    best_score = score
                    save_checkpoint(model.state_dict(), best)
            if epoch < OPTIMAL.epochs:
                neighbours = mine_neighbours(model, queries, gallery, args.dataset, device, args.workers)
        save_checkpoint({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "run": run,
            "epoch": epoch, "neighbours": neighbours, "best_score": best_score,
        }, latest)
        print(json.dumps(metrics), flush=True)
    save_checkpoint(model.state_dict(), final)


def main():
    parser = argparse.ArgumentParser(description="Train ProbInfoNCE with the paper's hyperparameters.")
    parser.add_argument("--dataset", choices=SPLITS, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="Local DINOv3 ConvNeXt-B model.safetensors.")
    source.add_argument("--resume", action="store_true", help="Resume from latest.pt in --output.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    splits = ("val",) if args.dataset == "cvact" else SPLITS[args.dataset]
    if args.split not in splits:
        parser.error(f"--split for {args.dataset} training must be one of {', '.join(splits)}")
    train(args)


if __name__ == "__main__":
    main()
