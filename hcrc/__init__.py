"""Hierarchical conformal risk control for LLM-generated clinical XML (pilot)."""
from .tree import FlatTree, DEFAULT_WEIGHTS, SCAFFOLD_TAGS
from .align import align, missed_weight
from .calibrate import (default_grid, loss_matrices, crc_threshold, weighted_crc_threshold,
                        ltt_threshold, hb_pvalue, hoeffding_pvalue)
from .repair import prune_and_repair, is_valid, REQUIRED
