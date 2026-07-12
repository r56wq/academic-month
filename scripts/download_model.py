"""Download the base model from ModelScope into a local cache directory."""

from __future__ import annotations

import argparse
from modelscope import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="google/gemma-3-270m")
    parser.add_argument("--local-dir", default="../models/gemma-3-270m")
    args = parser.parse_args()
    path = snapshot_download(args.model_id, local_dir=args.local_dir)
    print(path)


if __name__ == "__main__":
    main()
