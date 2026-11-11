"""Generate the synthetic train/val/test splits."""

import argparse

from dms.synthetic import write_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    write_dataset(args.out, seed=args.seed)
    print(f"Wrote train/val/test splits to {args.out}/")


if __name__ == "__main__":
    main()
