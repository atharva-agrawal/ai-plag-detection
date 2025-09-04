#!/usr/bin/env python3
import argparse, os, math

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True, help="Input JSONL")
    ap.add_argument("--outdir", required=True, help="Output dir for shards")
    ap.add_argument("--shards", type=int, required=True, help="Number of shards")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Count lines first
    total = 0
    with open(args.infile, "rb") as f:
        for _ in f:
            total += 1
    if total == 0:
        raise SystemExit("Input file has 0 lines.")

    per = math.ceil(total / args.shards)
    shard_id = 0
    out = None
    written = 0

    with open(args.infile, "rb") as f:
        for i, line in enumerate(f):
            if out is None or written >= per:
                if out is not None:
                    out.close()
                shard_path = os.path.join(args.outdir, f"shard_{shard_id:03d}.jsonl")
                out = open(shard_path, "wb")
                shard_id += 1
                written = 0
            out.write(line)
            written += 1

    if out is not None:
        out.close()

    print(f"Split {total} lines into {shard_id} shard(s) in {args.outdir}")

if __name__ == "__main__":
    main()
