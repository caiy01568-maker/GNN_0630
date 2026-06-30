#!/usr/bin/env python3
"""Heterogeneous relational GNN floorplan model.

This file owns only the model definition.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn

from input_data_processor import Netlist

class GNN(nn.Module):
    """Predict normalized block centers and log-aspect ratios from a Netlist."""
    def __init__(
        self, 
        block_input_dim: int, 
        pin_input_dim: int, 
        hidden_dim: int = 128, 
        num_layers: int = 4, # the number of GNN layers
        max_center_norm: float = 4.0,
        max_log_aspect: float = 4.1,
        dropout_p: float = 0.0,
    ):
        """Define model components."""
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_center_norm = max_center_norm
        self.max_log_aspect = max_log_aspect

        # hidden representation of blocks
        self.block_encoder = nn.Sequential( #multiple layers
            nn.Linear(block_input_dim, hidden_dim), # all connected layer
            nn.GELU(), # activation function
            nn.LayerNorm(hidden_dim), #normalization layer
        )

        # hidden representation of pins
        self.pin_encoder = nn.Sequential(
            nn.Linear(pin_input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # GNN layers
        self.layers = nn.ModuleList(
            [
                GNNLayer(hidden_dim, dropout_p=dropout_p)
                for _ in range(num_layers)
            ]
        )

        # Prediction head: block hidden vector -> [cx_norm, cy_norm, log_aspect]
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )


    def forward(self, netlist: Netlist) -> torch.Tensor:
        block_h = self.block_encoder(netlist.block_nodes.feat)
        pin_h   = self.pin_encoder(netlist.pin_nodes.feat)

        for layer in self.layers:
            block_h, pin_h = layer(block_h, pin_h, netlist)

        raw_output = self.head(block_h)

        center     = self.max_center_norm * torch.tanh(raw_output[:, 0:2] / self.max_center_norm)
        log_aspect = self.max_log_aspect  * torch.tanh(raw_output[:, 2:3] / self.max_log_aspect)

        return torch.cat([center, log_aspect], dim=-1)

class GNNLayer(nn.Module):
    """One heterogeneous message-passing layer."""

    def __init__(self, hidden_dim: int, edge_dim: int = 1, dropout_p: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Message network for block-to-block edges.
        self.bb_msg = self._mlp(2 * hidden_dim + edge_dim, hidden_dim)
        self.p2b_msg = self._mlp(2 * hidden_dim + edge_dim, hidden_dim)
        self.b2p_msg = self._mlp(2 * hidden_dim + edge_dim, hidden_dim)
        self.cluster_msg = self._mlp(2 * hidden_dim, hidden_dim)
        self.mib_msg = self._mlp(2 * hidden_dim, hidden_dim)

        # Update networks after relation-wise aggregation.
        self.block_update = self._mlp(4 * hidden_dim, hidden_dim)
        self.pin_update = self._mlp(2 * hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.pin_norm = nn.LayerNorm(hidden_dim)

        # Dropout is disabled when dropout_p = 0.0.
        self.dropout = nn.Dropout(dropout_p)

    def forward(
        self,
        block_h: torch.Tensor,
        pin_h: torch.Tensor,
        netlist: Netlist,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update block and pin hidden vectors by one message-passing step."""

        # Store relation-wise incoming messages for every block.
        bb_msg = torch.zeros_like(block_h)
        pb_msg = torch.zeros_like(block_h)
        cl_msg = torch.zeros_like(block_h)
        mib_msg = torch.zeros_like(block_h)

        bb_den = block_h.new_zeros((block_h.shape[0], 1))
        pb_den = block_h.new_zeros((block_h.shape[0], 1))
        cl_den = block_h.new_zeros((block_h.shape[0], 1))
        mib_den = block_h.new_zeros((block_h.shape[0], 1))

        # Store incoming messages for every pin.
        pin_msg = torch.zeros_like(pin_h)
        pin_den = pin_h.new_zeros((pin_h.shape[0], 1))

        # Block-to-block message passing.
        bb = netlist.b2b_edges
        if bb.edge_index.numel() > 0:
            src = bb.edge_index[0]
            dst = bb.edge_index[1]
            edge_attr = bb.edge_attr

            msg_input = torch.cat(
                [block_h[src], block_h[dst], edge_attr],
                dim=-1,
            )
            msg = self.bb_msg(msg_input)
            
            w = bb.edge_weight.unsqueeze(-1).to(dtype=msg.dtype, device=msg.device)
            bb_msg = bb_msg.index_add(0, dst, msg * w)
            bb_den = bb_den.index_add(0, dst, w)

        # Pin-to-block message passing.
        pb = netlist.pb_edges
        if pb.pin_index.numel() > 0:
            pin_idx = pb.pin_index
            block_idx = pb.block_index
            edge_attr = pb.edge_attr

            msg_input = torch.cat(
                [pin_h[pin_idx], block_h[block_idx], edge_attr],
                dim=-1,
            )
            msg = self.p2b_msg(msg_input)

            w = pb.edge_weight.unsqueeze(-1).to(dtype=msg.dtype, device=msg.device)
            pb_msg = pb_msg.index_add(0, block_idx, msg * w)
            pb_den = pb_den.index_add(0, block_idx, w)

        # Block-to-pin message passing.
        if pb.pin_index.numel() > 0:
            pin_idx = pb.pin_index
            block_idx = pb.block_index
            edge_attr = pb.edge_attr

            msg_input = torch.cat(
                [block_h[block_idx], pin_h[pin_idx], edge_attr],
                dim=-1,
            )
            msg = self.b2p_msg(msg_input)

            w = pb.edge_weight.unsqueeze(-1).to(dtype=msg.dtype, device=msg.device)
            pin_msg = pin_msg.index_add(0, pin_idx, msg * w)
            pin_den = pin_den.index_add(0, pin_idx, w)

        # Cluster message passing.
        ce = netlist.cluster_edges
        if ce is not None and ce.edge_index.numel() > 0:
            src = ce.edge_index[0]
            dst = ce.edge_index[1]

            msg_input = torch.cat(
                [block_h[src], block_h[dst]],
                dim=-1,
            )
            msg = self.cluster_msg(msg_input)

            cl_msg = cl_msg.index_add(0, dst, msg)
            cl_den = cl_den.index_add(
                0,
                dst,
                block_h.new_ones((msg.shape[0], 1)),
            )

        # MIB message passing.
        me = netlist.mib_edges
        if me is not None and me.edge_index.numel() > 0:
            src = me.edge_index[0]
            dst = me.edge_index[1]

            msg_input = torch.cat(
                [block_h[src], block_h[dst]],
                dim=-1,
            )
            msg = self.mib_msg(msg_input)

            mib_msg = mib_msg.index_add(0, dst, msg)
            mib_den = mib_den.index_add(
                0,
                dst,
                block_h.new_ones((msg.shape[0], 1)),
            )

        # Average each relation type separately.
        agg_bb = bb_msg / bb_den.clamp_min(1e-9)
        agg_pb = pb_msg / pb_den.clamp_min(1e-9)
        agg_cluster = cl_msg / cl_den.clamp_min(1.0)
        agg_mib = mib_msg / mib_den.clamp_min(1.0)

        # Merge relation-wise messages and update block hidden vectors.
        merged = torch.cat(
            [agg_bb, agg_pb, agg_cluster, agg_mib],
            dim=-1,
        )
        block_h = self.norm1(block_h + self.dropout(self.block_update(merged)))
        block_h = self.norm2(block_h + self.dropout(self.ffn(block_h)))

        # Average block-to-pin messages and update pin hidden vectors.
        agg_pin = pin_msg / pin_den.clamp_min(1e-9)
        pin_input = torch.cat([pin_h, agg_pin], dim=-1)
        pin_h = self.pin_norm(pin_h + self.dropout(self.pin_update(pin_input)))

        return block_h, pin_h


    @staticmethod
    def _mlp(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

