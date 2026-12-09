from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def _path(root: Path, value):
    if value in (None, ""):
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proxy_train.yaml")
    parser.add_argument("--variant", choices=["M0", "M1", "M2", "M3"], help="Architecture ablation variant (M0, M1, M2, M3).")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--branch-finetune-epochs", type=int)
    parser.add_argument("--folds", nargs="+", type=int, help="1-based fold subset to train.")
    parser.add_argument("--output-root")
    parser.add_argument("--pretrained-checkpoint")
    parser.add_argument("--device")
    args = parser.parse_args()

    root = ROOT
    with (root / args.config).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    from random_field_analysis.training.kfold import TrainConfig, run_kfold_training

    config = TrainConfig(
        data_root=_path(root, raw["data_root"]),
        fos_file=_path(root, raw["fos_file"]),
        output_root=_path(root, args.output_root or raw["output_root"]),
        kfold=int(raw.get("kfold", 10)),
        num_slopes=int(raw.get("num_slopes", 10)),
        epochs=int(raw.get("epochs", 50) if args.epochs is None else args.epochs),
        branch_finetune_epochs=int(
            raw.get("branch_finetune_epochs", 3)
            if args.branch_finetune_epochs is None
            else args.branch_finetune_epochs
        ),
        batch_size=int(raw.get("batch_size", 1)),
        learning_rate=float(raw.get("learning_rate", 1e-4)),
        fs_scale_min=float(raw.get("fs_scale_min", 0.5)),
        fs_scale_max=float(raw.get("fs_scale_max", 3.5)),
        validation_holdout=int(raw.get("validation_holdout", 1500)),
        device=str(args.device or raw.get("device", "cuda:0")),
        seed=int(raw.get("seed", 42)),
        pretrained_checkpoint=_path(root, args.pretrained_checkpoint or raw.get("pretrained_checkpoint")),
        variant=str(args.variant or raw.get("variant", "M0")),
        dis_topk=raw.get("dis_topk"),
        folds=None if not args.folds else tuple(args.folds),
    )
    run_kfold_training(config)

if __name__ == "__main__":
    main()
