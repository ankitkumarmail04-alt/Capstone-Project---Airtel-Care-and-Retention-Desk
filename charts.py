"""Chart functions whose properties are checked without writing image files."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    frame = tickets.copy()
    frame["resolution_hours"] = pd.to_numeric(frame["resolution_hours"], errors="coerce")
    means = frame.loc[frame.city.isin(METRO)].groupby("city")["resolution_hours"].mean().reindex(METRO)
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(f"Metro ticket resolution: mean {means.mean():.1f} hours")
    return fig


def chart_resolution_hist(tickets):
    values = pd.to_numeric(tickets["resolution_hours"], errors="coerce").dropna()
    fig, ax = plt.subplots()
    ax.hist(values, bins=30)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Closed ticket resolution times (n={len(values)})")
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number")
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    ax.set_title(f"Feature correlation matrix ({len(corr.columns)} numeric features)")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig
