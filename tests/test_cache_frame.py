"""Parquet cache helpers must survive a missing/broken parquet engine."""

from __future__ import annotations

import pandas as pd
import pytest

from neme_anima import output


def _df() -> pd.DataFrame:
    return pd.DataFrame({"scene_idx": [0, 1], "start_frame": [0, 50], "end_frame": [49, 99]})


def test_roundtrip_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "scenes.parquet"
    output.write_cache_frame(_df(), path)
    assert path.read_bytes()[:4] == b"PAR1"
    pd.testing.assert_frame_equal(output.read_cache_frame(path), _df())
    assert not (tmp_path / "scenes.parquet.part").exists()


def test_falls_back_to_pickle_without_engine(tmp_path, monkeypatch):
    def boom(self, *a, **kw):
        raise ImportError("Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'.")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    path = tmp_path / "tracklets.parquet"
    output.write_cache_frame(_df(), path)
    assert path.read_bytes()[:4] != b"PAR1"
    pd.testing.assert_frame_equal(output.read_cache_frame(path), _df())
    assert not (tmp_path / "tracklets.parquet.part").exists()
