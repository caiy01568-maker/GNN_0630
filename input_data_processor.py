#!/usr/bin/env python3
"""Input processing for the heterogeneous relational GNN floorplan flow.

This module owns testcase-dependent calculations used by ML training and
inference: Laplacian centers, node features, sparse edge tensors, and the
single Netlist object consumed by the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

EPS = 1e-9
Position = Tuple[float, float, float, float]

"""
Heterogeneous Relational GNN

Node types:
    block
    pin

Edge types:
    block <-> block
    pin   <-> block

Prediction target:
    only block nodes predict (cx, cy, log_aspect)
    pin nodes do not predict floorplan rectangle
"""
@dataclass
class BlockNodeTensors:
    """
    Tensor table for all block nodes.
    
    feat [B, Fb]: block-only features for model input

    Fb = 15:
        [0]     log1p(area) / log1p(sum(area))   # log1p(x) = ln(1+x)
        [1]     math.sqrt(area) / scale
        [2]     fixed flag (0/1)
        [3]     preplaced flag (0/1)
        [4]     has_mib (0/1)
        [5]     has_cluster (0/1)
        [6]     log1p(mib_id)
        [7]     log1p(cluster_id)
        [8-11]  boundary bits [left, right, top, bottom]
        [12-13] analytic_center / scale
        [14]    log1p(B2B degree)
    """

    feat: torch.Tensor              # [B, Fb]
    areas: torch.Tensor             # [B]  - for legalizer / decoder
    base_widths: torch.Tensor       # [B]  - for legalizer / decoder
    base_heights: torch.Tensor      # [B]  - for legalizer / decoder
    xy_mask: torch.Tensor           # [B] bool = preplaced_mask
    wh_mask: torch.Tensor           # [B] bool = preplaced_mask | fixed_mask

@dataclass
class PinNodeTensors:
    """
    Tensor table for all pin nodes.

    feat [P, Fp = 2]:
        [0]  pos_x / scale
        [1]  pos_y / scale
    """
    feat: torch.Tensor      # [P, 2]
    pos: torch.Tensor       # [P, 2]  physical coordinates, for evaluation 

@dataclass
class BBEdgeTensors:
    """
    Block-to-block edges. Both (i->j) and (j->i) stored explicitly.

    edge_attr  [Ebb, 1]: [log1p(weight)] - fed to edge MLP for message modulation
    edge_weight [Ebb]:    raw weight     - used for weighted scatter normalisation
    """
    edge_index:  torch.Tensor   # [2, Ebb]
    edge_attr:   torch.Tensor   # [Ebb, 1]
    edge_weight: torch.Tensor   # [Ebb]


@dataclass
class PBEdgeTensors:
    """
    Pin-block bipartite edges. Direction set by caller:
        P->B:  src=pin_index,   dst=block_index
        B->P:  src=block_index, dst=pin_index

    edge_attr  [Epb, 1]: [log1p(weight)]
    edge_weight [Epb]:    raw weight
    """
    pin_index:   torch.Tensor   # [Epb]  indexes into pin node space
    block_index: torch.Tensor   # [Epb]  indexes into block node space
    edge_attr:   torch.Tensor   # [Epb, 1]
    edge_weight: torch.Tensor   # [Epb]

@dataclass
class ClusterEdgeTensors:
    """
    Intra-cluster edges. Blocks in the same cluster must abut.
    Both (i,j) and (j,i) stored explicitly.
    group_id identifies which cluster each edge belongs to (for loss scatter).
    """
    edge_index: torch.Tensor   # [2, E_cluster]
    group_id:   torch.Tensor   # [E_cluster]

@dataclass
class MIBEdgeTensors:
    """
    Intra-MIB edges. Blocks in the same MIB group must have identical (w, h).
    Both (i,j) and (j,i) stored explicitly.
    group_id identifies which MIB group each edge belongs to (for loss scatter).
    Ex.
    edge_index = [[0,1,0,2,1,2],
                  [1,0,2,0,2,1]]
    group_id =    [1,1,1,1,1,1]
    """
    edge_index: torch.Tensor   # [2, E_mib]
    group_id:   torch.Tensor   # [E_mib]

@dataclass
class Netlist:
    """
    Complete heterogeneous GNN input graph for one floorplan instance.

    Node spaces:
        block: B nodes, indexed 0..B-1
        pin:   P nodes, indexed 0..P-1

    Edge types:
        b2b_edges:     block -> block  (wirelength)
        pb_edges:      pin  <-> block   (external connectivity; direction set by caller)
        cluster_edges: block -> block  (grouping constraint; None if no clusters)
        mib_edges:     block -> block  (shape consistency;   None if no MIB groups)

    Batching: collate_netlist_batch maintains two independent offset counters-
    one for block indices, one for pin indices. These are computed by the
    collate function and are not stored here.
    """
    scale:       float
    block_count: int
    pin_count:   int

    block_nodes:   BlockNodeTensors
    pin_nodes:     PinNodeTensors
    b2b_edges:     BBEdgeTensors
    pb_edges:      PBEdgeTensors
    cluster_edges: Optional[ClusterEdgeTensors] = None
    mib_edges:     Optional[MIBEdgeTensors]     = None


@dataclass
class AnalyticalConfig:
    dtype: torch.dtype = torch.float64
    laplacian_reg: float = 1e-3
    preplaced_anchor: float = 1e6


class InputDataProcessor:
    """Convert raw contest tensors into compact model-ready Netlist."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.config = AnalyticalConfig()

    def build_netlist(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: Optional[torch.Tensor] = None,
    ) -> Netlist:
        areas = area_targets.detach().cpu().float().clamp_min(EPS)
        constraints_cpu = constraints.detach().cpu().float()
        pins_cpu = _sanitize_pins(pins_pos)
        b2b_cpu = _safe_rows(b2b_connectivity, 3)
        p2b_cpu = _safe_rows(p2b_connectivity, 3)
        targets = _sanitize_target_positions(target_positions, block_count)

        analytic = self._solve_laplacian_centers(
            block_count, areas, b2b_cpu, p2b_cpu, pins_cpu, constraints_cpu, targets
        )
        scale = _geometry_scale(areas, analytic, pins_cpu)
        base_widths, base_heights = _base_shapes(areas, constraints_cpu, targets)
        b2b_degree = _block_b2b_degree(block_count, b2b_cpu)

        block_nodes = BlockNodeTensors(
            feat=_build_block_features(areas, constraints_cpu, analytic, b2b_degree, scale),
            areas=areas,
            base_widths=base_widths,
            base_heights=base_heights,
            xy_mask=constraints_cpu[:, 1].bool(),
            wh_mask=constraints_cpu[:, 0].bool() | constraints_cpu[:, 1].bool(),
        )
        pin_nodes = PinNodeTensors(
            feat=(pins_cpu / scale).float() if pins_cpu.numel() else torch.empty(0, 2, dtype=torch.float32),
            pos=pins_cpu.float(),
        )
        return Netlist(
            scale=float(scale),
            block_count=int(block_count),
            pin_count=int(pins_cpu.shape[0]),
            block_nodes=block_nodes,
            pin_nodes=pin_nodes,
            b2b_edges=_build_b2b_edges(b2b_cpu, block_count),
            pb_edges=_build_pb_edges(p2b_cpu, block_count, int(pins_cpu.shape[0])),
            cluster_edges=_build_group_edges(constraints_cpu[:, 3], block_count, ClusterEdgeTensors),
            mib_edges=_build_group_edges(constraints_cpu[:, 2], block_count, MIBEdgeTensors),
        )

    def _solve_laplacian_centers(
        self,
        block_count: int,
        areas: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        lap = torch.eye(block_count, dtype=cfg.dtype) * cfg.laplacian_reg
        bx = torch.zeros(block_count, dtype=cfg.dtype)
        by = torch.zeros(block_count, dtype=cfg.dtype)

        for edge in b2b_connectivity:
            i, j = int(edge[0].item()), int(edge[1].item())
            w = max(float(edge[2].item()), EPS)
            if 0 <= i < block_count and 0 <= j < block_count and i != j:
                lap[i, i] += w
                lap[j, j] += w
                lap[i, j] -= w
                lap[j, i] -= w

        for edge in p2b_connectivity:
            pin_id, block_id = int(edge[0].item()), int(edge[1].item())
            w = max(float(edge[2].item()), EPS)
            if 0 <= block_id < block_count and 0 <= pin_id < pins_pos.shape[0]:
                lap[block_id, block_id] += w
                bx[block_id] += w * float(pins_pos[pin_id, 0].item())
                by[block_id] += w * float(pins_pos[pin_id, 1].item())

        for i in range(block_count):
            if bool(constraints[i, 1]) and _valid_target(target_positions[i]):
                x, y, w, h = map(float, target_positions[i].tolist())
                lap[i, i] += cfg.preplaced_anchor
                bx[i] += cfg.preplaced_anchor * (x + 0.5 * w)
                by[i] += cfg.preplaced_anchor * (y + 0.5 * h)

        try:
            cx = torch.linalg.solve(lap, bx)
            cy = torch.linalg.solve(lap, by)
        except RuntimeError:
            cx = torch.arange(block_count, dtype=cfg.dtype)
            cy = torch.zeros(block_count, dtype=cfg.dtype)
        return torch.stack([cx, cy], dim=-1).float()


def _safe_rows(tensor: torch.Tensor, width: int) -> torch.Tensor:
    data = tensor.detach().cpu().float()
    if data.numel() == 0:
        return torch.empty(0, width, dtype=torch.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    data = data[:, :width]
    return data[data[:, 0] != -1]


def _sanitize_pins(pins_pos: torch.Tensor) -> torch.Tensor:
    data = pins_pos.detach().cpu().float()
    if data.numel() == 0:
        return torch.empty(0, 2, dtype=torch.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    data = data[:, :2]
    return data[data[:, 0] != -1]


def _sanitize_target_positions(target_positions: Optional[torch.Tensor], block_count: int) -> torch.Tensor:
    if target_positions is None:
        return torch.full((block_count, 4), -1.0, dtype=torch.float32)
    data = target_positions.detach().cpu().float()
    if data.ndim != 2 or data.shape != (block_count, 4):
        raise ValueError(
            f"target_positions must have shape ({block_count}, 4), got {tuple(data.shape)}."
        )
    return data


def _valid_target(row: torch.Tensor) -> bool:
    return bool(row.numel() >= 4 and row[0] >= 0.0 and row[1] >= 0.0 and row[2] > 0.0 and row[3] > 0.0)


def _base_shapes(areas: torch.Tensor, constraints: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    widths = torch.sqrt(areas).float()
    heights = torch.sqrt(areas).float()
    fixed_or_preplaced = constraints[:, 0].bool() | constraints[:, 1].bool()
    for i in range(int(areas.shape[0])):
        if bool(fixed_or_preplaced[i]) and _valid_target(targets[i]):
            widths[i] = targets[i, 2]
            heights[i] = targets[i, 3]
    return widths, heights


def _geometry_scale(areas: torch.Tensor, analytic_centers: torch.Tensor, pins_pos: torch.Tensor) -> float:
    total_area_scale = math.sqrt(max(float(areas.sum().item()), 1.0))
    analytic_scale = float(analytic_centers.abs().max().item()) if analytic_centers.numel() else 0.0
    pin_scale = float(pins_pos.abs().max().item()) if pins_pos.numel() else 0.0
    return max(total_area_scale, analytic_scale, pin_scale, 1.0)


def _block_b2b_degree(block_count: int, b2b_connectivity: torch.Tensor) -> torch.Tensor:
    degree = torch.zeros(block_count, dtype=torch.float32)
    for edge in b2b_connectivity:
        i, j = int(edge[0].item()), int(edge[1].item())
        w = abs(float(edge[2].item()))
        if 0 <= i < block_count and 0 <= j < block_count and i != j:
            degree[i] += w
            degree[j] += w
    return degree


def _boundary_bits(boundary: torch.Tensor) -> torch.Tensor:
    b = boundary.long()
    left = ((b & 1) != 0).float()
    right = ((b & 2) != 0).float()
    top = ((b & 4) != 0).float()
    bottom = ((b & 8) != 0).float()
    return torch.stack([left, right, top, bottom], dim=-1)


def _build_block_features(
    areas: torch.Tensor,
    constraints: torch.Tensor,
    analytic_centers: torch.Tensor,
    b2b_degree: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    total_area = max(float(areas.sum().item()), 1.0)
    mib_id = constraints[:, 2].clamp_min(0.0)
    cluster_id = constraints[:, 3].clamp_min(0.0)
    feat = torch.cat(
        [
            (torch.log1p(areas) / max(math.log1p(total_area), EPS)).unsqueeze(-1),
            (torch.sqrt(areas) / scale).unsqueeze(-1),
            (constraints[:, 0:1] != 0).float(),
            (constraints[:, 1:2] != 0).float(),
            (mib_id != 0).float().unsqueeze(-1),
            (cluster_id != 0).float().unsqueeze(-1),
            torch.log1p(mib_id).unsqueeze(-1),
            torch.log1p(cluster_id).unsqueeze(-1),
            _boundary_bits(constraints[:, 4]),
            analytic_centers / scale,
            torch.log1p(b2b_degree).unsqueeze(-1),
        ],
        dim=-1,
    ).float()
    if feat.shape[1] != 15:
        raise RuntimeError(f"block feature dimension must be 15, got {feat.shape[1]}")
    return feat


def _build_b2b_edges(b2b_connectivity: torch.Tensor, block_count: int) -> BBEdgeTensors:
    src: List[int] = []
    dst: List[int] = []
    attr: List[List[float]] = []
    weight: List[float] = []
    for edge in b2b_connectivity:
        i, j = int(edge[0].item()), int(edge[1].item())
        w = max(float(edge[2].item()), EPS)
        if 0 <= i < block_count and 0 <= j < block_count and i != j:
            lw = math.log1p(w)
            src.extend([i, j])
            dst.extend([j, i])
            attr.extend([[lw], [lw]])
            weight.extend([w, w])
    if not src:
        return BBEdgeTensors(
            edge_index=torch.empty(2, 0, dtype=torch.long),
            edge_attr=torch.empty(0, 1, dtype=torch.float32),
            edge_weight=torch.empty(0, dtype=torch.float32),
        )
    return BBEdgeTensors(
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(attr, dtype=torch.float32),
        edge_weight=torch.tensor(weight, dtype=torch.float32),
    )


def _build_pb_edges(p2b_connectivity: torch.Tensor, block_count: int, pin_count: int) -> PBEdgeTensors:
    pins: List[int] = []
    blocks: List[int] = []
    attr: List[List[float]] = []
    weight: List[float] = []
    for edge in p2b_connectivity:
        p, b = int(edge[0].item()), int(edge[1].item())
        w = max(float(edge[2].item()), EPS)
        if 0 <= p < pin_count and 0 <= b < block_count:
            pins.append(p)
            blocks.append(b)
            attr.append([math.log1p(w)])
            weight.append(w)
    if not pins:
        return PBEdgeTensors(
            pin_index=torch.empty(0, dtype=torch.long),
            block_index=torch.empty(0, dtype=torch.long),
            edge_attr=torch.empty(0, 1, dtype=torch.float32),
            edge_weight=torch.empty(0, dtype=torch.float32),
        )
    return PBEdgeTensors(
        pin_index=torch.tensor(pins, dtype=torch.long),
        block_index=torch.tensor(blocks, dtype=torch.long),
        edge_attr=torch.tensor(attr, dtype=torch.float32),
        edge_weight=torch.tensor(weight, dtype=torch.float32),
    )


def _build_group_edges(group_ids: torch.Tensor, block_count: int, edge_cls):
    groups: Dict[int, List[int]] = {}
    for i in range(block_count):
        gid = int(float(group_ids[i].item()))
        if gid > 0:
            groups.setdefault(gid, []).append(i)

    src: List[int] = []
    dst: List[int] = []
    edge_gid: List[int] = []
    for gid, members in groups.items():
        if len(members) < 2:
            continue
        for a in members:
            for b in members:
                if a == b:
                    continue
                src.append(a)
                dst.append(b)
                edge_gid.append(gid)
    if not src:
        return None
    return edge_cls(
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        group_id=torch.tensor(edge_gid, dtype=torch.long),
    )
