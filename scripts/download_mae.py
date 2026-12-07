#!/usr/bin/env python3
"""Pre-fetch the MAE feature extractors of Deng et al. (Goodeat/drifting) and convert them to PyTorch.

Run it once on a machine with internet access (e.g. a cluster login node) before training:
    python scripts/download_mae.py                 # mae640 (the paper's default)
    python scripts/download_mae.py mae640 mae256
Weights go to $CYCLEDRIFT_CACHE/mae/<id>/ (default ~/.cache/cycledrift/mae/<id>/). Converting MAE-640 needs ~30 GB RAM.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cycledrift.hub import MAE_IDS, resolve_mae  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('names', nargs='*', default=['mae640'], choices=sorted(MAE_IDS))
    for name in ap.parse_args().names:
        print(f'{name}: {resolve_mae(name)}')


if __name__ == '__main__':
    main()
