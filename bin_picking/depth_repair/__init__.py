"""Neural depth repair module exports."""

from bin_picking.depth_repair.base import DepthRepairModel
from bin_picking.depth_repair.promptda_hf import PromptDADepthRepair

__all__ = ["DepthRepairModel", "PromptDADepthRepair"]
