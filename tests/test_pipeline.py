from pathlib import Path

import numpy as np
import pytest

from src import pipeline as p

DF = p.load(Path(__file__).parents[1] / "data" / "energy_efficiency.csv")


def test_dataset_shape():
    assert DF.shape == (768, 9)
    assert p.shape_groups(DF).nunique() == 12


def test_random_split_is_a_partition():
    parts = p.random_split(DF)
    ids = [set(d.index) for d in parts]
    assert sum(map(len, ids)) == len(DF) and len(set.union(*ids)) == len(DF)


def test_grouped_folds_never_share_a_shape():
    seen = []
    for held, train, test in p.grouped_folds(DF):
        assert not set(p.shape_groups(train)) & set(p.shape_groups(test))
        seen += held
    assert len(seen) == len(set(seen)) == 12


def test_scaling_learns_from_training_rows_only():
    train, _, _ = p.random_split(DF)
    x = p.preprocessor().fit(train[p.FEATURES]).transform(train[p.FEATURES])
    assert x.shape[1] == 14 and x.min() == 0 and x.max() == pytest.approx(1)


def test_linear_model_beats_the_mean():
    train, _, test = p.random_split(DF)
    pred = p.linear_model().fit(train[p.FEATURES], train[p.TARGET]).predict(test[p.FEATURES])
    mean = np.full(len(test), train[p.TARGET].mean())
    assert p.score(test[p.TARGET], pred)["RMSE"] < p.score(test[p.TARGET], mean)["RMSE"] / 2
