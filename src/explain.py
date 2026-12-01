"""Explain high-class probability on a common output scale."""
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from src.train import ROOT, split_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['lr','rf','xgb'], default='lr')
    parser.add_argument('--samples', type=int, default=30)
    args = parser.parse_args()
    runs = ROOT/'runs'
    X_train, X_test, _, _, _ = split_data(pd.read_excel(ROOT/'data/maritime_dataset_final.xlsx'))
    saved = joblib.load(runs/f'{args.model}.joblib')  # Load only artifacts generated locally.
    pipe = saved['pipeline']
    high = saved['labels'].index('High')
    pre = pipe.named_steps['preprocess']
    names = pre.get_feature_names_out()
    background = pd.DataFrame(pre.transform(X_train.sample(50, random_state=42)), columns=names)
    sample = pd.DataFrame(pre.transform(X_test.sample(args.samples, random_state=42)), columns=names)
    downstream = pipe[1:]
    explainer = shap.Explainer(lambda x: downstream.predict_proba(np.asarray(x))[:, high], background, algorithm='permutation', seed=42)
    values = explainer(sample, max_evals=2*len(names)+1)
    shap.plots.bar(values, show=False)
    plt.savefig(runs/f'{args.model}_shap_bar.png', dpi=150, bbox_inches='tight'); plt.close()
    shap.plots.waterfall(values[0], show=False)
    plt.savefig(runs/f'{args.model}_shap_waterfall.png', dpi=150, bbox_inches='tight'); plt.close()
    pd.DataFrame({'feature':names, 'mean_abs_shap':abs(values.values).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False).to_csv(runs/f'{args.model}_shap.csv',index=False)


if __name__ == '__main__':
    main()
