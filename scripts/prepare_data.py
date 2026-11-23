"""Download Matbench tasks and write data/processed/<task>.jsonl.gz.  [analysis env]

python scripts/prepare_data.py                 # all tasks in configs/data.yaml
python scripts/prepare_data.py --tasks jdft2d  # just one
"""

from __future__ import annotations

import argparse
import json

from crystalrep.config import PROCESSED, data_config
from crystalrep.data.matbench import prepare_task


def main() -> None:
    cfg = data_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=list(cfg["tasks"]))
    args = ap.parse_args()

    stats = []
    for task in args.tasks:
        s = prepare_task(task, cfg)
        print(
            f"{task:12s} raw={s['raw']:7d}  <=max_atoms={s['after_size_filter']:7d}  written={s['written']:7d}"
        )
        stats.append(s)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "prep_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
