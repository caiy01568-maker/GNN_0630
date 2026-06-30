#!/usr/bin/env python3
"""
Train the heterogeneous GNN floorplan model.

This file owns dataset loading, Netlist construction, training/evaluation loops,
and checkpoint saving. The model definition stays in ML_model.py.
"""

from __future__ import annotations

import argparse
import glob
import random
from dataclasses import replace
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from input_data_processor import InputDataProcessor, Netlist
from ML_model import GNN

EPS = 1e-9
RawCase = Sequence[torch.Tensor]
RawLabel = Tuple[torch.Tensor, torch.Tensor]

def main() -> None:
    # read arguments
    args = parse_args()
    if args.batch_size != 1:
        raise ValueError(
            "This rewritten ML_train.py uses single-case Netlist training. "
            "Please use --batch-size 1."
        )

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Load datas and labels
    if args.data and args.label:
        print(f"loading data:  {args.data}")
        print(f"loading label: {args.label}")
        data_cases = torch.load(Path(args.data), map_location="cpu")
        label_cases = torch.load(Path(args.label), map_location="cpu")
    else:
        data_root = Path(args.data_root)
        print(f"loading FloorSet Lite shards from: {data_root / 'floorset_lite'}")
        data_cases, label_cases = load_floorset_lite_cases(
            data_root=data_root,
            max_files=args.max_files,
            max_cases=args.max_cases,
        )
    
    if len(data_cases) != len(label_cases):
        raise ValueError(f"data/label length mismatch: {len(data_cases)} vs {len(label_cases)}")

    if not data_cases:
        raise ValueError("no data cases available for training")

    print(f"cases: {len(data_cases)}")

    cache_path = Path(args.netlist_cache) if args.netlist_cache else None

    if cache_path is not None and cache_path.exists() and not args.rebuild_netlist_cache:
        print(f"loading Netlist cache: {cache_path}")
        cache = torch.load(cache_path, map_location="cpu")
        netlists = cache["netlists"]

        if "label_cases" in cache:
            label_cases = cache["label_cases"]

    else:
        print("building Netlist cases...")
        netlists = build_netlist_cases(data_cases)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "netlists": netlists,
                    "label_cases": label_cases,
                },
                cache_path,
            )
            print(f"saved Netlist cache: {cache_path}")

    if len(netlists) != len(label_cases):
        raise ValueError(f"netlist/label length mismatch: {len(netlists)} vs {len(label_cases)}")
    
    if not netlists:
        raise ValueError("no Netlist cases available for training")

    dataset = build_training_samples(
        netlists=netlists,
        label_cases=label_cases,
    )

    train_dataset, valid_dataset = split_dataset(
        dataset=dataset,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_single,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_single,
    )

    model_config = {
        "block_input_dim": netlists[0].block_nodes.feat.shape[-1],
        "pin_input_dim": netlists[0].pin_nodes.feat.shape[-1],
        "hidden_dim": args.hidden_dim,
        "num_layers": args.layers,
        "max_center_norm": args.max_center_norm,
        "max_log_aspect": args.max_log_aspect,
        "dropout_p": args.dropout,
    }

    model = GNN(**model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_valid = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            center_weight=args.center_weight,
            aspect_weight=args.aspect_weight,
            accum_steps=args.accum_steps,
        )

        valid_loss = evaluate_one_epoch(
            model=model,
            loader=valid_loader,
            device=device,
            center_weight=args.center_weight,
            aspect_weight=args.aspect_weight,
        )

        if valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"epoch {epoch:04d} | "
            f"train {train_loss:.6f} | "
            f"valid {valid_loss:.6f} | "
            f"best {best_valid:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model_config,
            "training_args": vars(args),
        },
        out_path,
    )

    print(f"saved checkpoint: {out_path}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, default="..")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--out", type=str, default="GNN.pt")

    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-cases", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=1)

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.10)

    parser.add_argument("--max-center-norm", type=float, default=4.0)
    parser.add_argument("--max-log-aspect", type=float, default=4.1)

    parser.add_argument("--center-weight", type=float, default=1.0)
    parser.add_argument("--aspect-weight", type=float, default=0.25)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    
    parser.add_argument("--netlist-cache", type=str, default=None)
    parser.add_argument("--rebuild-netlist-cache", action="store_true")
    
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)

    return parser.parse_args()

def load_floorset_lite_cases(
    data_root: Path,
    max_files: int | None = None,
    max_cases: int | None = None,
) -> Tuple[List[List[torch.Tensor]], List[RawLabel]]:
    """Load FloorSet Lite cases from original layouts*.th shard path."""

    files = sorted(glob.glob(str(data_root / "floorset_lite" / "worker_*" / "layouts*.th")))

    if max_files is not None:
        files = files[:max_files]

    if not files:
        raise FileNotFoundError(f"no layouts*.th files under {data_root / 'floorset_lite'}")

    data_cases: List[List[torch.Tensor]] = []
    label_cases: List[RawLabel] = []

    for file_path in files:
        shard = torch.load(Path(file_path), map_location="cpu")

        for idx in range(int(shard[0].shape[0])):
            block_info = shard[0][idx].float()
            b2b = shard[1][idx].float()
            p2b = shard[2][idx].float()
            pins = shard[3][idx].float()

            # FloorSet Lite order after pins_pos is tree_sol, fp_sol, metrics.
            # shard[4] is tree_sol [N-1, 3], not target_positions [N, 4].
            fp_rects = shard[5][idx].float()
            fp_rects = fp_rects[:, [2, 3, 0, 1]]
            metrics = shard[6][idx].float()

            data_cases.append([block_info, b2b, p2b, pins, fp_rects])
            label_cases.append((metrics, fp_rects))

            if max_cases is not None and len(data_cases) >= max_cases:
                return data_cases, label_cases

    return data_cases, label_cases

def build_netlist_cases(
    data_cases: Sequence[RawCase | Netlist],
    verbose: bool = True,
) -> List[Netlist]:
    """Build Netlist objects for all cases."""

    processor = InputDataProcessor(verbose=False)
    netlists: List[Netlist] = []

    for case_id, case in enumerate(data_cases):
        if isinstance(case, Netlist):
            netlist = case
        else:
            netlist = raw_case_to_netlist(case, processor)

        netlists.append(netlist)

        if verbose and (case_id + 1) % 10 == 0:
            print(f"built Netlist for {case_id + 1} cases")

    return netlists

def raw_case_to_netlist(raw_case: RawCase, processor: InputDataProcessor) -> Netlist:
    """Convert one raw contest case into a Netlist."""

    block_info, b2b, p2b, pins = raw_case[:4]
    block_count = int(block_info.shape[0])

    target_positions = None
    if len(raw_case) >= 5:
        candidate = raw_case[4]
        if (
            torch.is_tensor(candidate)
            and candidate.ndim == 2
            and candidate.shape == (block_count, 4)
        ):
            target_positions = candidate.float()

    return processor.build_netlist(
        block_count=block_count,
        area_targets=block_info[:, 0].float(),
        b2b_connectivity=b2b.float(),
        p2b_connectivity=p2b.float(),
        pins_pos=pins.float(),
        constraints=block_info[:, 1:].float(),
        target_positions=target_positions,
    )

def build_training_samples(
    netlists: Sequence[Netlist],
    label_cases: Sequence[RawLabel],
) -> List[dict]:
    """Convert Netlist cases and labels into supervised training samples."""

    if len(netlists) != len(label_cases):
        raise ValueError("netlists and label_cases must have the same length")

    samples = []

    for netlist, label in zip(netlists, label_cases):
        label_rects = _extract_label_rects(label)
        rects = label_to_rects(label_rects)

        if rects.shape[0] != netlist.block_count:
            raise ValueError(
                f"label block count mismatch: {rects.shape[0]} vs {netlist.block_count}"
            )

        target_centers = rects_to_centers(rects) / float(netlist.scale)
        target_log_aspect = rects_to_log_aspect(rects)

        target = torch.cat(
            [target_centers, target_log_aspect],
            dim=-1,
        ).float()

        samples.append(
            {
                "netlist": netlist,
                "target": target,
            }
        )

    return samples

def _extract_label_rects(label) -> torch.Tensor:
    """Extract floorplan rectangles from a label record."""

    if isinstance(label, (tuple, list)) and len(label) >= 2:
        return label[1]

    if torch.is_tensor(label):
        return label

    raise TypeError(f"unsupported label type: {type(label)}")

def label_to_rects(label_rects: torch.Tensor) -> torch.Tensor:
    """Accept only [N, 4] labels in [x, y, w, h] format."""

    data = label_rects.detach().cpu().float()

    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(
            f"label rectangles must have shape [N, 4] as [x, y, w, h], "
            f"got shape {tuple(data.shape)}"
        )

    if not torch.isfinite(data).all():
        raise ValueError("label rectangles contain NaN or Inf")

    if (data[:, 2:4] <= 0).any():
        raise ValueError("label width/height must be positive")

    return data.clone()

def rects_to_centers(rects: torch.Tensor) -> torch.Tensor:
    """Convert [x, y, w, h] rectangles into [cx, cy]."""

    x = rects[:, 0:1]
    y = rects[:, 1:2]
    w = rects[:, 2:3]
    h = rects[:, 3:4]

    return torch.cat([x + 0.5 * w, y + 0.5 * h], dim=-1)

def rects_to_log_aspect(rects: torch.Tensor) -> torch.Tensor:
    """Convert [x, y, w, h] rectangles into log(width / height)."""

    w = rects[:, 2:3].clamp_min(EPS)
    h = rects[:, 3:4].clamp_min(EPS)

    return torch.log(w / h)

def split_dataset(
    dataset: Sequence[dict],
    valid_ratio: float,
    seed: int,
) -> Tuple[Subset, Subset]:
    """Split dataset into train and validation subsets."""

    n = len(dataset)
    if n < 2:
        raise ValueError(f"at least 2 samples are required for train/validation split, got {n}")

    if not (0.0 < valid_ratio < 1.0):
        raise ValueError(f"valid_ratio must be between 0 and 1, got {valid_ratio}")
    
    indices = list(range(n))

    rng = random.Random(seed)
    rng.shuffle(indices)

    valid_count = int(round(n * valid_ratio))
    valid_count = max(1, min(valid_count, n - 1))

    valid_indices = indices[:valid_count]
    train_indices = indices[valid_count:]

    if not train_indices:
        raise ValueError("empty train split")
    if not valid_indices:
        raise ValueError("empty validation split")

    return Subset(dataset, train_indices), Subset(dataset, valid_indices)

def collate_single(batch):
    """DataLoader: keep one Netlist per optimization step."""
    if len(batch) != 1:
        raise ValueError("single-case training requires batch_size=1")
    return batch[0]

def train_one_epoch(
    model: GNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    center_weight: float,
    aspect_weight: float,
    accum_steps: int,
) -> float:
    model.train()

    accum_steps = max(int(accum_steps), 1)

    total_loss = 0.0
    total_cases = 0

    optimizer.zero_grad(set_to_none=True)

    for step, sample in enumerate(loader, start=1):
        netlist = netlist_to_device(sample["netlist"], device)
        target = sample["target"].to(device)

        pred = model(netlist)
        loss = floorplan_loss(
            pred=pred,
            target=target,
            center_weight=center_weight,
            aspect_weight=aspect_weight,
        )

        (loss / accum_steps).backward()

        if step % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().cpu())
        total_cases += 1

    if total_cases % accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return total_loss / max(total_cases, 1)

@torch.no_grad()
def evaluate_one_epoch(
    model: GNN,
    loader: DataLoader,
    device: str,
    center_weight: float,
    aspect_weight: float,
) -> float:
    model.eval()

    total_loss = 0.0
    total_cases = 0

    for sample in loader:
        netlist = netlist_to_device(sample["netlist"], device)
        target = sample["target"].to(device)

        pred = model(netlist)
        loss = floorplan_loss(
            pred=pred,
            target=target,
            center_weight=center_weight,
            aspect_weight=aspect_weight,
        )

        total_loss += float(loss.detach().cpu())
        total_cases += 1

    return total_loss / max(total_cases, 1)

def floorplan_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    center_weight: float = 1.0,
    aspect_weight: float = 0.25,
) -> torch.Tensor:
    """Supervised loss on normalized center and log-aspect."""

    pred_center = pred[:, 0:2]
    pred_log_aspect = pred[:, 2:3]

    target_center = target[:, 0:2]
    target_log_aspect = target[:, 2:3]

    center_loss = F.smooth_l1_loss(pred_center, target_center)
    aspect_loss = F.smooth_l1_loss(pred_log_aspect, target_log_aspect)

    return center_weight * center_loss + aspect_weight * aspect_loss

def netlist_to_device(netlist: Netlist, device: str) -> Netlist:
    """Move all tensors inside one Netlist to the selected device."""

    block_nodes = replace(
        netlist.block_nodes,
        feat=netlist.block_nodes.feat.to(device),
        areas=netlist.block_nodes.areas.to(device),
        base_widths=netlist.block_nodes.base_widths.to(device),
        base_heights=netlist.block_nodes.base_heights.to(device),
        xy_mask=netlist.block_nodes.xy_mask.to(device),
        wh_mask=netlist.block_nodes.wh_mask.to(device),
    )

    pin_nodes = replace(
        netlist.pin_nodes,
        feat=netlist.pin_nodes.feat.to(device),
        pos=netlist.pin_nodes.pos.to(device),
    )

    b2b_edges = replace(
        netlist.b2b_edges,
        edge_index=netlist.b2b_edges.edge_index.to(device),
        edge_attr=netlist.b2b_edges.edge_attr.to(device),
        edge_weight=netlist.b2b_edges.edge_weight.to(device),
    )

    pb_edges = replace(
        netlist.pb_edges,
        pin_index=netlist.pb_edges.pin_index.to(device),
        block_index=netlist.pb_edges.block_index.to(device),
        edge_attr=netlist.pb_edges.edge_attr.to(device),
        edge_weight=netlist.pb_edges.edge_weight.to(device),
    )

    cluster_edges = None
    if netlist.cluster_edges is not None:
        cluster_edges = replace(
            netlist.cluster_edges,
            edge_index=netlist.cluster_edges.edge_index.to(device),
            group_id=netlist.cluster_edges.group_id.to(device),
        )

    mib_edges = None
    if netlist.mib_edges is not None:
        mib_edges = replace(
            netlist.mib_edges,
            edge_index=netlist.mib_edges.edge_index.to(device),
            group_id=netlist.mib_edges.group_id.to(device),
        )

    return replace(
        netlist,
        block_nodes=block_nodes,
        pin_nodes=pin_nodes,
        b2b_edges=b2b_edges,
        pb_edges=pb_edges,
        cluster_edges=cluster_edges,
        mib_edges=mib_edges,
    )

if __name__ == "__main__":
    main()