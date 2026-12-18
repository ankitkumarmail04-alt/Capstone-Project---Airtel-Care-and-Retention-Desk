from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

ROOT = Path(__file__).resolve().parent.parent


def test_city_bar_contract():
    fig = chart_city_bar(pd.read_csv(ROOT / "data" / "clean" / "tickets.csv"))
    try:
        ax = fig.axes[0]
        assert any(char.isdigit() for char in ax.get_title())
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


def test_resolution_hist_contract():
    fig = chart_resolution_hist(pd.read_csv(ROOT / "data" / "clean" / "tickets.csv"))
    try:
        ax = fig.axes[0]
        assert any(char.isdigit() for char in ax.get_title())
        assert len(ax.patches) > 5
    finally:
        plt.close(fig)


def test_corr_heatmap_contract():
    fig = chart_corr_heatmap(pd.read_csv(ROOT / "outputs" / "subscriber_features.csv"))
    try:
        assert any(char.isdigit() for char in fig.axes[0].get_title())
    finally:
        plt.close(fig)
