"""Checkpoint loading helpers.

The SB-CNN encoder was refactored into a single ``nn.Sequential`` (commit
c401ea0), which renamed the conv blocks from ``conv1``/``conv2``/``conv3`` to
``encoder.0``/``encoder.1``/``encoder.2``. Checkpoints saved before that change
therefore no longer load into the current ``SBCNNSed``. The helpers here
translate the legacy keys so the existing trained weights stay usable without
retraining.
"""

import logging

import torch

logger = logging.getLogger(__name__)

# Legacy block/attribute name -> current module path inside ``SBCNNSed``.
# Order matters: more specific prefixes must be listed before the generic block.
_LEGACY_KEY_RENAMES: tuple[tuple[str, str], ...] = (
    # Legacy block 3 has no pooling layer, so its BatchNorm sits at index 2 while
    # the refactored block always reserves index 2 for the pooling slot.
    ("conv3.2", "encoder.2.3"),
    ("conv3.0", "encoder.2.0"),
    ("conv1.", "encoder.0."),
    ("conv2.", "encoder.1."),
    ("conv3.", "encoder.2."),
)

# Prefixes used by the legacy (pre-refactor) checkpoint layout.
_LEGACY_PREFIXES = ("conv1.", "conv2.", "conv3.")


def remap_legacy_state_dict(state_dict):
    """Return ``state_dict`` with legacy ``conv*`` keys renamed.

    Keys already in the current layout (e.g. ``classifier.*``) are passed
    through unchanged.
    """
    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix, replacement in _LEGACY_KEY_RENAMES:
            if key.startswith(prefix):
                new_key = replacement + key[len(prefix) :]
                break
        remapped[new_key] = value
    return remapped


def load_model_state_dict(model: torch.nn.Module, checkpoint) -> None:
    """Load ``checkpoint["model_state_dict"]`` into ``model``.

    Checkpoints in the legacy ``conv1``/``conv2``/``conv3`` layout are detected
    and remapped automatically, so both old and new checkpoints load.
    """
    state_dict = checkpoint["model_state_dict"]
    if any(key.startswith(_LEGACY_PREFIXES) for key in state_dict):
        logger.info("Legacy checkpoint layout detected; remapping keys.")
        state_dict = remap_legacy_state_dict(state_dict)
    model.load_state_dict(state_dict)
