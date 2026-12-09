#!/usr/bin/env python3
"""Prepare source-matched Mach-5 full-run inputs from the archived WOR-100 input."""
import argparse
import hashlib
from pathlib import Path


TEMPLATE_SHA = "a980390e4d1c7541dfa53b8b91567daa765ea930cb7374dd8c14bfde94eb1b78"


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"expected exactly one occurrence: {before!r}")
    return text.replace(before, after)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    source = args.template.read_bytes()
    if hashlib.sha256(source).hexdigest() != TEMPLATE_SHA:
        raise ValueError("WOR-100 template SHA mismatch")
    base = source.decode()
    base = replace_once(base, "<output1>\nfile_type = hst\ndcycle = 1",
                        "<output1>\nfile_type = hst\ndcycle = 100")
    base = replace_once(base, "<output4>\nfile_type = rst\ndt = 1e60",
                        "<output4>\nfile_type = rst\ndt = 0.002")
    base = replace_once(base, "ncycle_out = 100\n", "ncycle_out = 1000\n")
    high = replace_once(base, "nx1 = 2048\nx1min", "nx1 = 1024\nx1min")
    high = replace_once(high, "x2min = -5.859375", "x2min = -11.71875")
    high = replace_once(high, "x2max = 5.859375", "x2max = 11.71875")
    high = replace_once(high, "x3min = -5.859375", "x3min = -11.71875")
    high = replace_once(high, "x3max = 5.859375", "x3max = 11.71875")
    high = replace_once(high, "numlevel = 2", "numlevel = 4")
    args.out.mkdir(parents=True)
    for name, text in (("n4096_control.input", base),
                       ("n8192_threelevel.input", high)):
        path = args.out / name
        path.write_text(text)
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
