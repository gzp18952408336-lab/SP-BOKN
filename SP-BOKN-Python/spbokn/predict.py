"""Load one saved task solution and evaluate physical coordinates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import AdaptedModel, FrozenMixture, LocalOperator, ResidualNet


def load_solution(path, device="cpu"):
    p = torch.load(path, map_location="cpu", weights_only=True)

    def operator():
        return LocalOperator(p["op_width"], p["op_depth"])

    if p["adapted"]:
        weights = p["weights"]["mixture.alpha"]
        mixture = FrozenMixture([operator() for _ in weights], weights)
        net = AdaptedModel(mixture, ResidualNet(p["res_width"], p["res_depth"]))
    else:
        net = operator()
    net.load_state_dict(p["weights"])
    net.to(device).eval().requires_grad_(False)
    lo, span, c, scale, shift = [p[k].to(device) for k in ("lo", "span", "condition", "scale", "shift")]

    def field(xyz):
        xyz = torch.as_tensor(xyz, device=device, dtype=lo.dtype)
        return net(2 * (xyz - lo) / span - 1, c) * scale + shift

    return field


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("coordinates", type=Path, help="CSV with x,y,z in metres")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8192)
    args = parser.parse_args()
    if args.output.resolve() in {args.checkpoint.resolve(), args.coordinates.resolve()}:
        parser.error("Output must not overwrite an input")
    field = load_solution(args.checkpoint, args.device)
    chunks = pd.read_csv(args.coordinates, usecols=["x", "y", "z"], chunksize=args.batch)
    for i, chunk in enumerate(chunks):
        xyz = chunk[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite coordinates")
        chunk[["u", "v", "w", "p", "c"]] = field(xyz).cpu().numpy()
        chunk.to_csv(args.output, mode="a" if i else "w", header=not i, index=False)


if __name__ == "__main__":
    main()
