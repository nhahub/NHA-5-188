"""Prepare and inspect the original per-frame UR Fall dataset."""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def prepare(output: Path):
    matplotlib.use("Agg")
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "sequence", "frame", "label",
        "HeightWidthRatio", "MajorMinorRatio",
        "BoundingBoxOccupancy", "MaxStdXZ",
        "HHmaxRatio", "H", "D", "P40"
    ]

    falls_url = "https://fenix.ur.edu.pl/mkepski/ds/data/urfall-cam0-falls.csv"
    adls_url = "https://fenix.ur.edu.pl/mkepski/ds/data/urfall-cam0-adls.csv"

    falls = pd.read_csv(falls_url, header=None, names=columns)
    adls = pd.read_csv(adls_url, header=None, names=columns)

    print("Fall data shape:", falls.shape)
    print("ADL data shape:", adls.shape)

    falls["activity"] = "Fall"
    adls["activity"] = "ADL"

    df = pd.concat([falls, adls], ignore_index=True)

    print(df.head())

    print("Dataset shape:", df.shape)
    print()
    df.info()

    print(df.describe())

    print("Missing values:")
    print(df.isnull().sum())

    print("\nDuplicated rows:", df.duplicated().sum())

    print("Original posture labels:")
    print(df["label"].value_counts().sort_index())

    print("\nFall vs ADL:")
    print(df["activity"].value_counts())

    print(pd.crosstab(df["activity"], df["label"]))

    sns.countplot(data=df, x="activity")
    plt.title("Fall vs ADL")
    plt.xlabel("Activity")
    plt.ylabel("Number of Frames")
    plt.savefig(output.with_name(f"{output.stem}_activity_counts.png"), bbox_inches="tight")
    plt.close()

    sns.boxplot(data=df, x="activity", y="HeightWidthRatio")
    plt.title("Height-Width Ratio: Fall vs ADL")
    plt.savefig(output.with_name(f"{output.stem}_aspect_ratios.png"), bbox_inches="tight")
    plt.close()

    df["fall_target"] = df["activity"].map({
        "Fall": 1,
        "ADL": 0
    })

    print(df["fall_target"].value_counts())

    df.to_csv(output, index=False)

    print(f"Dataset saved to {output}")
    print("Final shape:", df.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.output)


if __name__ == "__main__":
    main()
