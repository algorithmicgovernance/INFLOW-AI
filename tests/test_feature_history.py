import matplotlib.pyplot as plt
import pandas as pd

from explanations.feature_history import _plot_year_by_year


def test_feature_history_grays_and_unlabels_years_before_2020(tmp_path, monkeypatch):
    figures = []
    original_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        figures.append(figure)
        return figure, axes

    monkeypatch.setattr("explanations.feature_history.plt.subplots", capture_subplots)
    monkeypatch.setattr("explanations.feature_history.plt.close", lambda figure: None)
    series = pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.to_datetime(["2019-06-01", "2020-06-01", "2026-06-01"]),
    )

    _plot_year_by_year(series, "Test feature", tmp_path / "history.png")

    axes = figures[0].axes[0]
    assert axes.lines[0].get_color() == "#999999"
    assert axes.lines[0].get_label() == "_nolegend_"
    assert {text.get_text() for text in axes.texts} == {"2020", "2026"}
    assert set(axes.get_legend_handles_labels()[1]) == {"2020", "2026"}
