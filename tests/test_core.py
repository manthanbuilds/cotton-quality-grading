"""Fast tests: simulation, data loading/splitting, metrics (no torch needed)."""
import numpy as np
import pytest

from src import config
from src.data import get_splits, load_images, load_samples
from src.metrics import grade_metrics
from src.simulate import main as simulate_main


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("cotton")
    simulate_main(n=200, out_dir=path, seed=1)
    return path


def test_simulation_writes_valid_dataset(data_dir):
    df = load_samples(data_dir)
    assert len(df) == 200
    assert set(df["grade"]) == set(config.GRADES)
    assert df[config.HVI_COLUMNS].notna().all().all()
    assert (data_dir / df["image_file"].iloc[0]).exists()


def test_grades_follow_hvi_quality(data_dir):
    df = load_samples(data_dir)
    means = df.groupby("grade")["uhml_mm"].mean()
    assert means["A"] > means["D"]  # best grade has longer fibre


def test_splits_are_disjoint_and_stratified(data_dir):
    df = load_samples(data_dir)
    sp = get_splits(df)
    all_idx = np.concatenate(list(sp.values()))
    assert len(all_idx) == len(set(all_idx)) == len(df)
    shares = [df["y"].iloc[idx].value_counts(normalize=True).sort_index().to_numpy()
              for idx in sp.values()]
    assert np.allclose(shares[0], shares[2], atol=0.06)


def test_load_images_shape(data_dir):
    df = load_samples(data_dir).head(5)
    imgs = load_images(df, data_dir)
    assert imgs.shape == (5, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert imgs.dtype == np.uint8


def test_missing_columns_raises(tmp_path):
    (tmp_path / "samples.csv").write_text("sample_id,image_file,grade\nS1,a.png,A\n")
    with pytest.raises(ValueError):
        load_samples(tmp_path)


def test_grade_metrics_perfect_and_off_by_one():
    y = np.array([0, 1, 2, 3])
    perfect = np.eye(4)
    m = grade_metrics(y, perfect)
    assert m["Accuracy"] == 1.0 and m["QWK"] == 1.0 and m["MAE (grades)"] == 0.0
    shifted = np.eye(4)[[1, 2, 3, 3]]  # first three are off by one grade
    m2 = grade_metrics(y, shifted)
    assert m2["Within-1-grade"] == 1.0 and m2["Accuracy"] == 0.25
