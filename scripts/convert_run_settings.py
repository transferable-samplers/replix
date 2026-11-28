"""Rewrite run_settings.json of run directories written by the old ``replix.run_remd`` so that
``replix.run_simulation`` resumes them: python scripts/convert_run_settings.py RUN_DIR [RUN_DIR ...]

Only the argument names changed (chunks and checkpoints are read as they are):
    swap_interval, frame_interval (steps)  ->  steps_per_swap, swaps_per_frame (= frame_interval / swap_interval)
    collision_rate                         ->  friction
    chunk_iterations                       ->  swaps_per_chunk
    device_loop, scramble*                 ->  dropped (a run that used --scramble cannot be converted)
    (new)                                      mode "remd", temperature None
The original is kept as run_settings.old.json. Already converted directories are left alone."""

import json
import sys
from pathlib import Path


def convert(args: dict) -> dict:
    if args.get("scramble"):
        raise ValueError("ran with --scramble, which run_simulation does not have")
    a = {k: v for k, v in args.items() if k != "device_loop" and not k.startswith("scramble")}
    swap = a.pop("swap_interval")
    frame = a.pop("frame_interval")
    if frame % swap:
        raise ValueError(f"frame_interval {frame} is not a multiple of swap_interval {swap}")
    a.update(
        steps_per_swap=swap,
        swaps_per_frame=frame // swap,
        friction=a.pop("collision_rate"),
        swaps_per_chunk=a.pop("chunk_iterations"),
        mode="remd",
        temperature=None,
    )
    return a


for d in map(Path, sys.argv[1:]):
    f = d / "run_settings.json"
    settings = json.loads(f.read_text())
    if "steps_per_swap" in settings["args"]:
        print(f"{d}: already converted")
        continue
    new = dict(settings, args=convert(settings["args"]))
    (d / "run_settings.old.json").write_text(f.read_text())
    f.write_text(json.dumps(new, indent=1))
    print(f"{d}: converted")
