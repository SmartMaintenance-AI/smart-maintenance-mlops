import pandas as pd
from pathlib import Path
from data.prepare_data import prepare_data, FEATURES, TARGET

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_dataset_exists():

    path = ROOT_DIR / "data" / "ai4i2020.csv"

    assert path.exists()


def test_dataset_not_empty():

    df = prepare_data()

    assert len(df) > 0


def test_no_missing_values():

    df = prepare_data()

    assert df.isnull().sum().sum() == 0


def test_columns():

    df = prepare_data()

    assert list(df.columns) == FEATURES + [TARGET]


def test_target():

    df = prepare_data()

    assert set(df[TARGET].unique()) == {0, 1}


def test_product_type():

    df = prepare_data()

    assert set(df["type"].unique()) == {"L", "M", "H"}


def test_no_data_leakage():

    df = prepare_data()

    forbidden_columns = {
        "UDI", "Product ID",
        "TWF", "HDF", "PWF", "OSF", "RNF"
    }

    assert forbidden_columns.isdisjoint(df.columns)