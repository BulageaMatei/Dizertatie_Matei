"""
Main entry point for the FER thesis experiments.

Usage examples:
    python main.py --experiment both    --dataset fer2013
    python main.py --experiment baseline --dataset fer2013
    python main.py --experiment cl       --dataset rafdb
    python main.py --experiment both     --dataset fer2013 --backbone resnet18 --epochs 30
    python main.py --run_name lr1e4_wd1e4_bs64 --lr 1e-4 --weight_decay 1e-4 --batch_size 64
"""

import argparse
import json
import os
from dataclasses import asdict

from config import Config, DataConfig, ModelConfig, TrainingConfig, CLConfig
from src.utils.run_logging import default_log_path, setup_run_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FER — Confident Learning for Annotation Uncertainty Reduction"
    )
    p.add_argument("--experiment", choices=["baseline", "cl", "both"], default="both",
                   help="Which experiment(s) to run (default: both)")
    p.add_argument("--dataset", choices=["fer2013", "ferplus", "rafdb"], default="fer2013",
                   help="Dataset to use (default: fer2013)")
    p.add_argument("--data_root", type=str, default="data/raw",
                   help="Directory containing the raw dataset files")
    p.add_argument("--backbone", choices=["resnet18", "resnet50", "efficientnet_b0"],
                   default="resnet50", help="CNN backbone (default: resnet50)")
    p.add_argument("--epochs", type=int, default=15,
                   help="Training epochs (default: 14)")
    p.add_argument("--batch_size", type=int, default=64,
                   help="Batch size (default: 64)")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Learning rate (default: 1e-4)")
    p.add_argument("--weight_decay", type=float, default=1e-4,
                   help="Adam weight decay / L2 (default: 1e-4)")
    p.add_argument("--dropout", type=float, default=0.4,
                   help="Dropout on classifier head (default: 0.4)")
    p.add_argument("--n_folds", type=int, default=5,
                   help="Number of CV folds for Confident Learning (default: 5)")
    p.add_argument(
        "--cl_issue_selection",
        choices=["prune", "mismatch", "both"],
        default="both",
        help="From-scratch CL: how to flag issues (default: both)",
    )
    p.add_argument(
        "--cl_calibration_iters",
        type=int,
        default=25,
        help="IPF iterations for calibrating the confident joint (default: 25)",
    )
    p.add_argument(
        "--cl_cv_checkpoint_metric",
        choices=["acc", "loss"],
        default="loss",
        help="K-fold CV: best fold model by val acc or val loss (default: loss).",
    )
    p.add_argument("--output_dir", type=str, default="outputs",
                   help="Root directory for saved results (default: outputs)")
    p.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Subfolder under output_dir for this run (e.g. lr1e4_wd1e4). "
        "Creates output_dir/run_name/baseline_* and .../cl_* so runs do not overwrite.",
    )
    p.add_argument(
        "--log_file",
        type=str,
        default=None,
        help="Append full stdout/stderr to this file. Default: outputs/logs/run_TIMESTAMP.log",
    )
    p.add_argument(
        "--no_log_file",
        action="store_true",
        help="Disable file logging (console only).",
    )
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed (default: 42)")
    p.add_argument("--no_pretrained", action="store_true",
                   help="Disable ImageNet pretrained weights")
    p.add_argument("--no_class_weights", action="store_true",
                   help="Disable class-imbalance reweighting")
    p.add_argument(
        "--checkpoint_metric",
        choices=["acc", "loss"],
        default="acc",
        help="Save best weights & early stopping on val accuracy ('acc') or val loss ('loss'). "
        "Use 'loss' if val loss rises while acc creeps (overfitting). "
        "K-fold CL uses cfg.cl.cv_checkpoint_metric (default: loss).",
    )
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    num_classes = 8 if args.dataset == "ferplus" else 7
    return Config(
        data=DataConfig(
            dataset=args.dataset,
            data_root=args.data_root,
        ),
        model=ModelConfig(
            backbone=args.backbone,
            num_classes=num_classes,
            pretrained=not args.no_pretrained,
            dropout=args.dropout,
        ),
        training=TrainingConfig(
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            use_class_weights=not args.no_class_weights,
            checkpoint_metric=args.checkpoint_metric,
        ),
        cl=CLConfig(
            n_folds=args.n_folds,
            issue_selection=args.cl_issue_selection,
            calibration_iterations=args.cl_calibration_iters,
            cv_checkpoint_metric=args.cl_cv_checkpoint_metric,
        ),
        output_dir=args.output_dir,
    )


def _effective_output_dir(args: argparse.Namespace) -> str:
    """Each hyperparameter setup gets its own tree: output_dir/run_name/..."""
    base = args.output_dir
    if args.run_name:
        return os.path.join(base, args.run_name)
    return base


def _save_run_manifest(path: str, args: argparse.Namespace, cfg: Config) -> None:
    os.makedirs(path, exist_ok=True)
    payload = {
        "cli_args": vars(args).copy(),
        "config": asdict(cfg),
    }
    out = os.path.join(path, "run_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Run] Manifest saved to {out}")


def print_header(cfg: Config) -> None:
    print("\n" + "=" * 65)
    print("  FER — Confident Learning for Annotation Uncertainty Reduction")
    print("=" * 65)
    print(f"  Dataset    : {cfg.data.dataset}")
    print(f"  Backbone   : {cfg.model.backbone}  (pretrained={cfg.model.pretrained})")
    print(f"  Epochs     : {cfg.training.num_epochs}")
    print(f"  Batch size : {cfg.training.batch_size}")
    print(f"  LR         : {cfg.training.learning_rate}")
    print(f"  Weight dec.: {cfg.training.weight_decay}")
    print(f"  Dropout    : {cfg.model.dropout}")
    print(f"  Checkpoint : val_{cfg.training.checkpoint_metric}")
    print(f"  Output root: {cfg.output_dir}")
    print(f"  Device     : {cfg.get_device()}")
    print("=" * 65 + "\n")


def main() -> None:
    args = parse_args()
    out_root = _effective_output_dir(args)

    if not args.no_log_file:
        log_path = args.log_file or default_log_path(out_root)
        abs_log = setup_run_logging(log_path)
        print(f"[Log] Full transcript also written to:\n      {abs_log}\n")

    cfg = build_config(args)
    cfg.output_dir = out_root
    _save_run_manifest(out_root, args, cfg)
    print_header(cfg)

    results: dict = {}

    if args.experiment in ("baseline", "both"):
        from experiments.run_baseline import run_baseline
        cfg.experiment_name = f"baseline_{cfg.data.dataset}"
        print(">>> Baseline experiment\n")
        results["baseline"] = run_baseline(cfg)

    if args.experiment in ("cl", "both"):
        from experiments.run_cl import run_confident_learning
        cfg.experiment_name = f"cl_{cfg.data.dataset}"
        print("\n>>> Confident Learning experiment\n")
        results["confident_learning"] = run_confident_learning(cfg)

    if "baseline" in results and "confident_learning" in results:
        bl = results["baseline"]
        cl = results["confident_learning"]
        print("\n" + "=" * 65)
        print("  FINAL COMPARISON")
        print("=" * 65)
        for key in ["accuracy", "macro_f1", "weighted_f1"]:
            b_val = bl.get(key, 0.0)
            c_val = cl.get(key, 0.0)
            delta = c_val - b_val
            sign = "+" if delta >= 0 else ""
            print(f"  {key:15s} : Baseline={b_val:.4f}  CL={c_val:.4f}  "
                  f"Delta={sign}{delta:.4f}")
        print("=" * 65 + "\n")

        summary_path = os.path.join(out_root, "comparison_summary.json")
        with open(summary_path, "w") as f:
            json.dump({"baseline": bl, "confident_learning": cl}, f, indent=2)
        print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
