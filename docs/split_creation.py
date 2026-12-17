"""How the split lists in data/splits/ were created.

This script documents the procedure described in Sect. 3.1 of the thesis. It
is not needed for the reproduction: the CSV files in data/splits/ are the
reference. A new run does not necessarily return the same IDs, because the
label files were listed without sorting and the order affects the random draw.

Requires pandas, scikit-learn and tifffile, which are not dependencies of
gfm_agb. LABEL_DIR holds the AGB label maps (*_agbm.tif) of the BioMassters
training partition.

    python docs/split_creation.py LABEL_DIR OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from sklearn.model_selection import train_test_split

VAL_TILES = 1737
SEED = 42
BIN_LABELS = ["Low", "Medium", "High"]
# Each subset is drawn from the next larger set: (volume, parent volume, rate).
SUBSETS = [(10, 100, 0.1), (5, 10, 0.5), (1, 5, 0.2)]
LABEL_FILE = re.compile(r"^([A-Za-z0-9]{8})_agbm\.tif$")


def train_val_split(label_dir: Path) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(label_dir, "*_agbm.tif")):
        tile_id = os.path.basename(path).split("_")[0]
        rows.append({"ID": tile_id, "mean": np.nanmean(tifffile.imread(path))})
    df = pd.DataFrame(rows)
    df["bin"] = pd.cut(df["mean"], bins=3, labels=BIN_LABELS)
    train, val = train_test_split(df, test_size=VAL_TILES, stratify=df["bin"], random_state=SEED)
    split = pd.concat([train.assign(split="train"), val.assign(split="val")])
    return split[["ID", "split"]].sort_values(by="ID")


def draw_subset(label_dir: Path, parent_ids: set[str], rate: float) -> pd.DataFrame:
    rows = []
    for name in os.listdir(label_dir):
        match = LABEL_FILE.match(name)
        if match and match.group(1) in parent_ids:
            image = tifffile.imread(os.path.join(label_dir, name))
            rows.append({"ID": match.group(1), "mean": np.mean(image)})
    df = pd.DataFrame(rows)
    df["bin"] = pd.cut(df["mean"], bins=3, labels=BIN_LABELS, include_lowest=True)
    return df.groupby("bin", observed=False).sample(frac=rate, random_state=SEED)[["ID"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the split lists of the thesis.")
    parser.add_argument("label_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = train_val_split(args.label_dir)
    split.to_csv(args.output_dir / "train_val_split_file_ids.csv", index=False)
    ids = {100: set(split.loc[split["split"] == "train", "ID"])}
    for volume, parent, rate in SUBSETS:
        subset = draw_subset(args.label_dir, ids[parent], rate)
        subset.to_csv(args.output_dir / f"train_subset_{volume}_file_ids.csv", index=False)
        ids[volume] = set(subset["ID"])


if __name__ == "__main__":
    main()
