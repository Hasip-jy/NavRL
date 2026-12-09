#!/usr/bin/env python3
"""Enumerate NavRL reset seeds whose route crosses the obstacle field."""

import argparse
import json

import numpy as np
import torch


MASKS = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
SHIFTS = torch.tensor([[0.0, 24.0, 0.0], [0.0, -24.0, 0.0], [24.0, 0.0, 0.0], [-24.0, 0.0, 0.0]])
SIDES = ("y+", "y-", "x+", "x-")
OPPOSITE = {("x+", "x-"), ("x-", "x+"), ("y+", "y-"), ("y-", "y+")}


def sample_position(side_index: int, device: str) -> torch.Tensor:
    position = 48.0 * torch.rand(1, 1, 3, device=device) - 24.0
    position[:, 0, 2] = 0.5 + torch.rand(1, device=device) * 2.0
    return position * MASKS[side_index].to(device).view(1, 1, 3) + SHIFTS[side_index].to(device).view(1, 1, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-seed", type=int, default=20261210)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    found = 0
    for seed in range(args.start_seed, args.start_seed + args.count):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        goal_side_index = int(np.random.randint(0, 4))
        goal = sample_position(goal_side_index, args.device)[0, 0]
        start_side_index = int(np.random.randint(0, 4))
        start = sample_position(start_side_index, args.device)[0, 0]

        start_side = SIDES[start_side_index]
        goal_side = SIDES[goal_side_index]
        distance = float(torch.linalg.vector_norm(goal - start).item())
        midpoint = 0.5 * (goal + start)
        midpoint_offset = float(torch.max(torch.abs(midpoint[:2])).item())
        if (start_side, goal_side) not in OPPOSITE or distance < 40.0 or midpoint_offset > 15.0:
            continue

        print(
            json.dumps(
                {
                    "seed": seed,
                    "start_side": start_side,
                    "goal_side": goal_side,
                    "distance_m": distance,
                    "midpoint_max_xy_offset_m": midpoint_offset,
                    "start": start.tolist(),
                    "goal": goal.tolist(),
                },
                sort_keys=True,
            )
        )
        found += 1
        if found >= args.limit:
            break


if __name__ == "__main__":
    main()
