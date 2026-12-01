import pandas as pd
from src.train import ROOT, split_data, build_model


def test_dataset_and_split():
    df = pd.read_excel(ROOT/'data/maritime_dataset_final.xlsx')
    assert len(df) == 25000
    assert df['risk_label'].value_counts().to_dict() == {'Low':12748,'Medium':11932,'High':320}
    X_train, X_test, y_train, y_test, labels = split_data(df)
    assert (len(X_train), len(X_test)) == (20000,5000)
    assert 'risk_probability' not in X_train
    assert 'risk_label' not in X_train
    assert set(X_train.index).isdisjoint(X_test.index)
    assert (y_test == list(labels.classes_).index('High')).sum() == 64


def test_logistic_pipeline():
    df = pd.read_excel(ROOT/'data/maritime_dataset_final.xlsx')
    X_train, X_test, y_train, _, _ = split_data(df)
    model = build_model('lr').fit(X_train, y_train)
    assert model.predict_proba(X_test.iloc[:5]).shape == (5,3)
