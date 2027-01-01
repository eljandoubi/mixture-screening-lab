from mixture_screening import figures

MAX_BYTES = 300 * 1024


def test_three_small_png_figures_are_drawn(results, tmp_path):
    paths = figures.make_figures(results["e1"], results["e2"], tmp_path)
    assert [p.name for p in paths] == [
        figures.SPLIT_FIGURE,
        figures.CAMPAIGN_FIGURE,
        figures.RANKING_FIGURE,
    ]
    for path in paths:
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert 5_000 < len(data) < MAX_BYTES
