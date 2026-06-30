#!/usr/bin/env python3
"""Contest optimizer entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent))

from iccad2026_evaluate import FloorplanOptimizer
from input_data_processor import InputDataProcessor
from legalizer import Legalization
from ML_inference import MLPlacementEngine

Position = Tuple[float, float, float, float]


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose=verbose)
        self.verbose = verbose
        self.input_data_processor = InputDataProcessor(verbose=verbose)
        self.ml_engine = MLPlacementEngine(verbose=verbose)
        self.legalizer = Legalization(verbose=verbose)

    def solve(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor = None,
    ) -> List[Position]:
        if block_count == 0:
            return []

        netlist = self.input_data_processor.build_netlist(
            block_count=block_count,
            area_targets=area_targets,
            b2b_connectivity=b2b_connectivity,
            p2b_connectivity=p2b_connectivity,
            pins_pos=pins_pos,
            constraints=constraints,
            target_positions=target_positions,
        )

        ml_floorplan = self.ml_engine.predict_floorplan(netlist)

        return self.legalizer.legalization_checker(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            ml_floorplan,
            target_positions,
        )
