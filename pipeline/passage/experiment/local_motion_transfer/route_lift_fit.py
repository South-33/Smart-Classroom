"""Refit the frozen RGB-motion architecture on diverse *consumed* routes.

No architecture, loss, event decoder or threshold search is performed here.
The existing 0.8 posterior policy is retained. The six 20261129 routes are
reserved and must not be loaded until weights and source hashes are committed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pipeline.passage.experiment.local_motion_transfer import temporal_net
from pipeline.passage.experiment.local_motion_transfer.motion_tape import digest


REQUIRED_CONSUMED_SOURCES = {
    # Initial oracle-silhouette experiment, previously opened (10 families).
    "b1287f1fc499996828dd80d53787d611f3706eeabe9e09d4a6caaf952326565a",
    # Source-return / RGB-motion test, development + opened holdout (10).
    "5234d0aaaaaadce8fe5f0734f0dc0206ba03f5c46fb6e58c884d796c2e2981f7",
    # New goal-walk route and exit-control stress, already scored (6).
    "fd99090758fda8c81215b3fc5bc2165f789528a681eda4726d2a3c268ddda9b2",
}
FIXED_THRESHOLD = .8
FAMILIES = 26


def fit(tapes: list[tuple[Path, Path]], frozen_future_plan: Path,
        weights_path: Path, metadata_path: Path) -> dict:
    if weights_path.exists() or metadata_path.exists():
        raise FileExistsError("model weights or metadata are already frozen")
    pending = json.loads(frozen_future_plan.read_text(encoding="utf-8"))
    if len(pending["cases"]) != 6 or pending.get("model_selection_allowed") is not False:
        raise ValueError("independent evaluation selection is not frozen")
    opened = {digest(path) for path, _ in tapes}
    if opened != REQUIRED_CONSUMED_SOURCES:
        raise ValueError("only three explicitly consumed source sets may train")
    scenes = temporal_net.load_scenes(tapes)
    families = {scene.family for scene in scenes}
    if len(families) != FAMILIES or len(scenes) != FAMILIES * 2:
        raise AssertionError("not all consumed positive/control training pairs were loaded")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fitted = temporal_net.train(scenes, device)
    state = {name: tensor.detach().cpu()
             for name, tensor in fitted.state_dict().items()}
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, weights_path)
    report = dict(kind="frozen_diverse_route_rgb_entry_motion_candidate_v3",
                  model_sha256=digest(weights_path),
                  code_sha256=digest(Path(temporal_net.__file__)),
                  fit_code_sha256=digest(Path(__file__)),
                  training_families=FAMILIES,
                  training_scenes=len(scenes),
                  consumed_training_source_sha256s=sorted(opened),
                  consumed_tape_manifest_sha256s=sorted(
                      digest(folder / "manifest.json") for _, folder in tapes),
                  reserved_future_source_plan_sha256=digest(frozen_future_plan),
                  threshold=FIXED_THRESHOLD,
                  threshold_retuned=False,
                  architecture_changed=False,
                  truth_usage="Physical actor-time entry labels in consumed synthetic sources only",
                  production_action="none_keep_P065",
                  real_school_accuracy_claim_allowed=False,
                  holdout_opened=False)
    metadata_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", action="append", nargs=2, required=True,
                        metavar=("SOURCE", "CACHE"))
    parser.add_argument("--future-plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    result = fit([(Path(s), Path(cache)) for s, cache in args.tape],
                 args.future_plan, args.model, args.metadata)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("consumed_tape_manifest_sha256s",
                                   "consumed_training_source_sha256s")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
