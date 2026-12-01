"""Local retraining with the archived best hyperparameters."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
CAT = ['origin_country', 'cargo_type', 'vessel_flag', 'shipping_company']
NUM = ['declared_weight_tons', 'weight_anomaly', 'route_deviation', 'port_congestion',
       'transshipment_count', 'container_age_days', 'container_seal_broken', 'documentation_issue']


def split_data(df):
    X = df[NUM + CAT].copy()
    encoder = LabelEncoder().fit(df['risk_label'])
    y = encoder.transform(df['risk_label'])
    return (*train_test_split(X, y, test_size=.2, random_state=42, stratify=y), encoder)


def build_model(name):
    models = {
        'lr': LogisticRegression(C=10, solver='lbfgs', max_iter=2000, class_weight='balanced', random_state=42),
        'rf': RandomForestClassifier(n_estimators=300, max_depth=20, max_features='sqrt', min_samples_leaf=2,
                                    min_samples_split=5, class_weight='balanced', random_state=42, n_jobs=2),
        'xgb': XGBClassifier(n_estimators=100, max_depth=7, learning_rate=.1, subsample=1., colsample_bytree=.8,
                             objective='multi:softprob', num_class=3, eval_metric='mlogloss', random_state=42, n_jobs=2),
    }
    pre = ColumnTransformer([('numeric', 'passthrough', NUM),
                             ('categorical', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), CAT)])
    steps = [('preprocess', pre)]
    if name == 'lr':
        steps.append(('scale', StandardScaler()))
    return Pipeline(steps + [('model', models[name])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['lr', 'rf', 'xgb', 'all'], default='all')
    parser.add_argument('--output', type=Path, default=ROOT/'runs')
    args = parser.parse_args()
    df = pd.read_excel(ROOT/'data/maritime_dataset_final.xlsx')
    X_train, X_test, y_train, y_test, encoder = split_data(df)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ['lr', 'rf', 'xgb'] if args.model == 'all' else [args.model]:
        pipe = build_model(name)
        kwargs = {'model__sample_weight': compute_sample_weight('balanced', y_train)} if name == 'xgb' else {}
        pipe.fit(X_train, y_train, **kwargs)
        pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)
        high = list(encoder.classes_).index('High')
        metrics = {'classification': classification_report(y_test, pred, target_names=encoder.classes_, output_dict=True, zero_division=0),
                   'classes': encoder.classes_.tolist(), 'confusion_matrix': confusion_matrix(y_test, pred).tolist(),
                   'weighted_roc_auc': roc_auc_score(y_test, proba, multi_class='ovr', average='weighted'),
                   'high_average_precision': average_precision_score(y_test == high, proba[:, high])}
        (args.output/f'{name}_metrics.json').write_text(json.dumps(metrics, indent=2))
        joblib.dump({'pipeline': pipe, 'labels': encoder.classes_.tolist()}, args.output/f'{name}.joblib', compress=3)
        print(name, 'accuracy:', metrics['classification']['accuracy'], 'high recall:', metrics['classification']['High']['recall'], flush=True)


if __name__ == '__main__':
    main()
