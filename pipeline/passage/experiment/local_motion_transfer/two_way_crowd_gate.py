"""Independently gate crowd-refitted frozen heads on unopened physical streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pipeline.passage.experiment.local_motion_transfer import (
    motion_tape, temporal_net, two_way_crowd_fit, two_way_gate,
)


def _load_frozen_models(stem: Path, plan: Path, device: torch.device) -> dict:
    metadata_path = stem.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata.get("kind") != "frozen_crowd_refit_motion_heads_v1"
        or metadata["reserved_plan_sha256"] != motion_tape.digest(plan)
        or metadata["fit_code_sha256"] != motion_tape.digest(Path(two_way_crowd_fit.__file__))
        or metadata["architecture_sha256"] != motion_tape.digest(Path(temporal_net.__file__))
        or metadata["holdout_opened"] is not False):
        raise ValueError("crowd-refit weights or reserved plan no longer match freeze")
    models = {}
    for direction in ("entry", "exit"):
        path = stem.with_name(f"{stem.name}-{direction}.pt")
        if metadata["model_sha256s"][direction] != motion_tape.digest(path):
            raise AssertionError(f"frozen crowd {direction} weights changed")
        model = temporal_net.CausalMotionNet().to(device)
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        model.eval()
        models[direction] = dict(model=model,
                                 threshold=metadata["selected_thresholds"][direction],
                                 model_sha256=metadata["model_sha256s"][direction])
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--model-stem", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_frozen_models(args.model_stem, args.plan, device)
    result = two_way_gate.score(args.plan, args.source, args.tape, args.result,
                                frozen_models=models)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
