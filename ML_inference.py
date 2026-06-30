#!/usr/bin/env python3
"""Runtime inference utilities for the heterogeneous relational GNN."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch

from input_data_processor import Netlist
from ML_model import GNN

Center = Tuple[float, float]
Position = Tuple[float, float, float, float]
EPS = 1e-9

class MLPlacementEngine:
    """Run the trained GNN on a Netlist and decode block rectangles."""

    def __init__(self, verbose: bool = False, device: str | None = None):
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()

    def predict_floorplan(self, netlist: Netlist) -> List[Position]:
        """Predict raw rectangles before legalization."""
        # Move tensosr to self.device
        block_nodes = replace(
            netlist.block_nodes,
            feat=netlist.block_nodes.feat.to(self.device),
            areas=netlist.block_nodes.areas.to(self.device),
            base_widths=netlist.block_nodes.base_widths.to(self.device),
            base_heights=netlist.block_nodes.base_heights.to(self.device),
            xy_mask=netlist.block_nodes.xy_mask.to(self.device),
            wh_mask=netlist.block_nodes.wh_mask.to(self.device),
        )

        pin_nodes = replace(
            netlist.pin_nodes,
            feat=netlist.pin_nodes.feat.to(self.device),
            pos=netlist.pin_nodes.pos.to(self.device),
        )

        b2b_edges = replace(
            netlist.b2b_edges,
            edge_index=netlist.b2b_edges.edge_index.to(self.device),
            edge_attr=netlist.b2b_edges.edge_attr.to(self.device),
            edge_weight=netlist.b2b_edges.edge_weight.to(self.device),
        )

        pb_edges = replace(
            netlist.pb_edges,
            pin_index=netlist.pb_edges.pin_index.to(self.device),
            block_index=netlist.pb_edges.block_index.to(self.device),
            edge_attr=netlist.pb_edges.edge_attr.to(self.device),
            edge_weight=netlist.pb_edges.edge_weight.to(self.device),
        )

        cluster_edges = None
        if netlist.cluster_edges is not None:
            cluster_edges = replace(
                netlist.cluster_edges,
                edge_index=netlist.cluster_edges.edge_index.to(self.device),
                group_id=netlist.cluster_edges.group_id.to(self.device),
            )

        mib_edges = None
        if netlist.mib_edges is not None:
            mib_edges = replace(
                netlist.mib_edges,
                edge_index=netlist.mib_edges.edge_index.to(self.device),
                group_id=netlist.mib_edges.group_id.to(self.device),
            )

        netlist_dev = replace(
            netlist,
            block_nodes=block_nodes,
            pin_nodes=pin_nodes,
            b2b_edges=b2b_edges,
            pb_edges=pb_edges,
            cluster_edges=cluster_edges,
            mib_edges=mib_edges,
        )

        # load model
        with torch.no_grad():
            prediction = self.model(netlist_dev).detach().cpu()

        scale = float(netlist.scale)
        prediction_centers_tensor = prediction[:, 0:2] * scale
        prediction_log_aspects_tensor = prediction[:, 2]

        # decode output
        prediction_centers: List[Center] = [(float(row[0]), float(row[1])) for row in prediction_centers_tensor]
        prediction_log_aspects: List[float] = [float(x) for x in prediction_log_aspects_tensor]

        return _decode_centers_to_rectangles(netlist, prediction_centers, prediction_log_aspects)


    def _load_model(self) -> GNN:
        # load checkpoints
        candidates = [
            Path(__file__).with_name("GNN.pt"), 
            Path(__file__).with_name("models") / "GNN.pt"
        ]
        model_path = next((path for path in candidates if path.exists()), None)
        if model_path is None:
            searched = ", ".join(str(path) for path in candidates)
            raise FileNotFoundError(f"GNN checkpoint not found. Searched: {searched}")
        checkpoint = torch.load(model_path, map_location=self.device)
        # construct model
        model = GNN(**dict(checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()
        if self.verbose:
            print(f"[ML] loaded heterogeneous GNN checkpoint from {model_path}")
        return model

def _decode_centers_to_rectangles(
    netlist: Netlist,
    centers: Sequence[Center],
    log_aspects: Optional[Sequence[float]] = None,
) -> List[Position]:
    """Decode predicted centers/log-aspects into rectangle tuples."""
    positions: List[Position] = []
    areas = netlist.block_nodes.areas.cpu()

    for i in range(netlist.block_count):
        log_aspect = 0.0 if log_aspects is None else float(log_aspects[i])
        log_aspect = max(min(log_aspect, 4.1), -4.1)

        aspect = math.exp(log_aspect)
        area = max(float(areas[i]), EPS)

        width = math.sqrt(area * aspect)
        height = area / max(width, EPS)

        cx, cy = centers[i]
        positions.append(
            (
                float(cx) - 0.5 * width,
                float(cy) - 0.5 * height,
                width,
                height,
            )
        )

    return positions