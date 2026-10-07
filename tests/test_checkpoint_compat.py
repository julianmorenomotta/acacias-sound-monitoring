from pathlib import Path

import pytest
import torch

from sbcnn_sed.model.models import SBCNNSed
from sbcnn_sed.utils.checkpoint import load_model_state_dict, remap_legacy_state_dict

CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "checkpoints" / "best_sed_model.pth"
)

# Legacy (pre-refactor) keys: blocks named conv1/conv2/conv3.
LEGACY_STATE_DICT = {
    "conv1.0.weight": torch.zeros(64, 1, 5, 5),
    "conv1.3.weight": torch.zeros(64),
    "conv2.0.weight": torch.zeros(64, 64, 5, 5),
    "conv2.3.weight": torch.zeros(64),
    "conv3.0.weight": torch.zeros(64, 64, 5, 5),
    "conv3.2.weight": torch.zeros(64),
    "classifier.2.weight": torch.zeros(64, 1024),
}


class TestLegacyCheckpointRemap:
    """Compatibility of legacy checkpoints with the current SBCNNSed."""

    def test_remap_renames_conv_blocks(self):
        remapped = remap_legacy_state_dict(LEGACY_STATE_DICT)
        assert "encoder.0.0.weight" in remapped
        assert "encoder.0.3.weight" in remapped
        assert "encoder.1.0.weight" in remapped
        assert "encoder.2.0.weight" in remapped
        # legacy block-3 BatchNorm is reindexed from 2 -> 3
        assert "encoder.2.3.weight" in remapped
        # non-legacy keys pass through untouched
        assert "classifier.2.weight" in remapped

    def test_remap_is_noop_for_current_layout(self):
        current = {"encoder.0.0.weight": torch.zeros(64, 1, 5, 5)}
        assert remap_legacy_state_dict(current) == current

    def test_remapped_keys_exist_in_current_model(self):
        model = SBCNNSed()
        expected = set(model.state_dict().keys())
        remapped = remap_legacy_state_dict(LEGACY_STATE_DICT)
        assert set(remapped.keys()).issubset(expected)

    @pytest.mark.skipif(
        not CHECKPOINT_PATH.exists(),
        reason="shipped checkpoint not present (git-lfs not pulled)",
    )
    def test_shipped_checkpoint_loads(self):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
        model = SBCNNSed()
        # Must not raise; this is the regression that shipped a broken artifact.
        load_model_state_dict(model, checkpoint)
