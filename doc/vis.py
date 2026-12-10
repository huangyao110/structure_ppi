import argparse
import sys
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import config


def _cm_to_inch(cm: float) -> float:
    return cm / 2.54


def _load_data(data: Union[pd.DataFrame, str, Path]) -> pd.DataFrame:
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return pd.read_csv(path)
    if isinstance(data, pd.DataFrame):
        return data
    raise TypeError(f"data must be DataFrame or file path, got {type(data)}")


def _make_group_labels(group_idx: pd.Series, group_size: int) -> pd.Series:
    def label(idx: int) -> str:
        start = idx * group_size + 1
        end = (idx + 1) * group_size
        return f"{start}-{end}"
    return group_idx.map(label)


def plot_boxgroup(
    data: Union[pd.DataFrame, str, Path],
    y_column: str,
    group_size: int = config.PLOT_GROUP_SIZE,
    title: Optional[str] = None,
    xlabel: str = config.PLOT_XLABEL,
    ylabel: Optional[str] = None,
    palette: str = config.PLOT_PALETTE,
    show_fliers: bool = False,
    figsize: Optional[tuple[float, float]] = None,
    dpi: int = config.PLOT_DPI,
    save_path: Optional[Union[str, Path]] = None,
) -> tuple[plt.Figure, plt.Axes]:
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    df = _load_data(data).copy()

    if y_column not in df.columns:
        raise KeyError(f"Column '{y_column}' not found in data")

    df["group_idx"] = df.index // group_size
    df["Group_Range"] = _make_group_labels(df["group_idx"], group_size)

    unique_groups = sorted(df["group_idx"].unique())
    order_labels = [_make_group_labels(i, group_size) for i in unique_groups]

    if figsize is None:
        fig_width_cm, fig_height_cm = config.PLOT_SIZE_CM
        figsize = (_cm_to_inch(fig_width_cm), _cm_to_inch(fig_height_cm))

    fig, ax = plt.subplots(figsize=figsize)
    sns.set_style("whitegrid")

    sns.boxplot(
        x="Group_Range",
        y=y_column,
        data=df,
        order=order_labels,
        palette=palette,
        showfliers=show_fliers,
        ax=ax,
    )

    ax.set_title(title or f"{y_column} Score Distribution (Group Size: {group_size})", fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel or y_column, fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig, ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Boxplot grouped by sequential index")
    parser.add_argument("-i", "--input", required=True, help="Input CSV file path")
    parser.add_argument("-c", "--column", required=True, help="Y-axis column name")
    parser.add_argument("-g", "--group-size", type=int, default=config.PLOT_GROUP_SIZE, help="Group size (default: %(default)s)")
    parser.add_argument("-t", "--title", default=None, help="Chart title")
    parser.add_argument("-o", "--output", default=None, help="Output image path")
    parser.add_argument("--xlabel", default=config.PLOT_XLABEL, help="X-axis label")
    parser.add_argument("--ylabel", default=None, help="Y-axis label")
    parser.add_argument("--palette", default=config.PLOT_PALETTE, help="Seaborn color palette")
    parser.add_argument("--show-fliers", action="store_true", help="Show outliers")
    parser.add_argument("--dpi", type=int, default=config.PLOT_DPI, help="Image DPI (default: %(default)s)")
    args = parser.parse_args()

    plot_boxgroup(
        data=args.input,
        y_column=args.column,
        group_size=args.group_size,
        title=args.title,
        xlabel=args.xlabel,
        ylabel=args.ylabel,
        palette=args.palette,
        show_fliers=args.show_fliers,
        dpi=args.dpi,
        save_path=args.output,
    )
    plt.show()
