import argparse
from pathlib import Path

from .config import Settings
from .prepare import make_plan, prepare


def main():
    parser = argparse.ArgumentParser(description="SWRO operator knowledge network")
    parser.add_argument("stage", choices=["extract", "plan", "prepare", "initial", "replay",
                                          "initialize", "train", "run"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--conditions", type=Path, default=Path("examples/conditions.csv"))
    parser.add_argument("--order", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--estimate-missing", action="store_true")
    mode.add_argument("--matched-only", action="store_true")
    parser.add_argument("--boundary-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true", help="Read raw fields without caching at extraction")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--index", type=int, help="Zero-based initial operator or replay fold")
    parser.add_argument("--count", type=int, help="Maximum additional sequential tasks")
    args = parser.parse_args()
    data, run = args.data.resolve(), args.run.resolve()
    if args.stage in {"extract", "plan", "prepare", "run"}:
        if args.stage == "run" and (run / "plan.npz").exists():
            parser.error("Run already prepared. Resume with the train command.")
        cfg = Settings.read(args.config)
        if args.stage != "extract" and (args.shards != 1 or args.shard):
            parser.error("Sharding is supported only by extract")
        if args.stage != "plan":
            prepare(data, run, cfg, args.workers, not args.no_cache, args.shard, args.shards)
        if args.stage == "extract":
            return
        if (run / "latest.pt").exists() or (run / "initial").exists() or (run / "replay").exists():
            parser.error("Existing training checkpoints. Resume with train or use a new directory.")
        make_plan(data, run, cfg, args.conditions, args.order, args.estimate_missing, args.matched_only)
        if args.stage != "run":
            return
    elif args.config is not None:
        parser.error("Training uses the settings.json saved by prepare")
    import torch
    from .experiment import Experiment
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    ex = Experiment(data, run, device, args.boundary_dir)
    if args.stage in {"initial", "replay"}:
        n = ex.cfg.groups if args.stage == "initial" else ex.cfg.initial
        if args.index is not None and not 0 <= args.index < n:
            parser.error(f"Expected --index from 0 to {n-1}")
        for j in range(n) if args.index is None else [args.index]:
            (ex.initial_operator if args.stage == "initial" else ex.replay)(j)
    elif args.stage == "initialize":
        ex.initialize()
    else:
        if args.count is not None and args.count < 1:
            parser.error("--count must be positive")
        ex.sequential(args.count)


if __name__ == "__main__":
    main()
