"""Train and evaluate the Stage 4 temporal fall classifier."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .classifier import DEFAULT_MODEL_DIR, FallClassifier

SEED = 42


def evaluate(y_true, predicted, scores):
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y_true, predicted),
        'precision': precision_score(y_true, predicted, zero_division=0),
        'recall': recall_score(y_true, predicted, zero_division=0),
        'f1': f1_score(y_true, predicted, zero_division=0),
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
        'false_positive_rate': float(fp / (tn + fp)) if tn + fp else None,
        'average_precision': average_precision_score(y_true, scores),
        'roc_auc': roc_auc_score(y_true, scores) if len(set(y_true)) == 2 else None,
        'false_positives': int(fp), 'false_negatives': int(fn)}

# Create preprocessing + model packages. Fit learns every step from training only.
def make_model(classifier, scaled=False, strategy='median'):
    steps = [('imputer', SimpleImputer(strategy=strategy))]
    if scaled:
        steps.append(('scaler', StandardScaler()))
    steps.append(('classifier', classifier))
    return Pipeline(steps)


def train(windows_path: Path, definitions_path: Path, output_dir: Path, feature_list_path: Path | None = None):
    matplotlib.use("Agg")
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Load and inspect the data without changing the source files.
    df = pd.read_csv(windows_path)
    definitions = pd.read_csv(definitions_path)
    if 'feature' not in definitions.columns:
        raise ValueError("The feature definitions CSV must contain a 'feature' column.")
    feature_columns = definitions['feature'].tolist()
    if len(feature_columns) != 83 or not all(isinstance(name, str) for name in feature_columns) or len(set(feature_columns)) != 83:
        raise ValueError("Stage 4 requires exactly 83 unique predictor names.")
    if feature_list_path is not None:
        feature_list = json.loads(feature_list_path.read_text(encoding="utf-8-sig"))
        if feature_list != feature_columns:
            raise ValueError("The JSON feature list and CSV definitions must have the same ordered predictors.")
    keys = ['sequence_id', 'camera_id', 'person_id', 'window_id']
    required = set(keys + feature_columns + [
        'fall_target', 'state_falling_frames', 'is_partial_window',
        'dominant_state_target', 'start_frame', 'end_frame', 'hip_y_speed_h_s_mean',
    ])
    if missing_columns := required - set(df.columns):
        raise ValueError(f"Stage 4 window CSV is missing columns: {sorted(missing_columns)}")
    partial = df['is_partial_window'].astype(str).str.lower().map(
        {'true': True, 'false': False, '1': True, '0': False}
    )
    if partial.isna().any():
        raise ValueError("is_partial_window must contain boolean flags (true/false or 1/0).")
    df['is_partial_window'] = partial.astype(bool)
    print('Dataset shape:', df.shape)
    print(df.head(3).to_string(index=False))
    print('\nFeature definitions:')
    print(definitions.head().to_string(index=False))
    df.info()


    # Select predictors by name, not by numeric data type.
    assert df['fall_target'].isin([0, 1]).all()
    assert df[feature_columns].select_dtypes(include='number').shape[1] == 83
    assert not np.isinf(df[feature_columns].to_numpy(dtype=float)).any()
    assert not df.duplicated(keys).any()
    assert (df['fall_target'] == (df['state_falling_frames'] >= 15).astype(int)).all()
    print('Rows, columns:', df.shape)
    print('Unique sequences:', df['sequence_id'].nunique())
    print('Target counts:\n', df['fall_target'].value_counts().sort_index())
    print('Partial-window counts:\n', df['is_partial_window'].value_counts())
    print('Excluded metadata/audit columns:\n', [c for c in df if c not in feature_columns])
    missing = df[feature_columns].isnull().sum().sort_values(ascending=False)
    print('Missing predictor cells:\n', missing[missing > 0].to_string())
    audit_cases = df[(df['fall_target'] == 1) & (df['dominant_state_target'] == 'UNKNOWN')]
    print('Positive windows with a tied/unknown dominant state:\n',
          audit_cases[keys].to_string(index=False))


    # Create one row per recording and split that table using the course function.
    sequence_table = df[['sequence_id']].drop_duplicates().sort_values('sequence_id').reset_index(drop=True)
    sequence_table['recording_type'] = sequence_table['sequence_id'].str.split('-').str[0]
    assert sequence_table['recording_type'].isin(['fall', 'adl']).all()
    development_table, test_table = train_test_split(
        sequence_table, test_size=0.20, random_state=SEED,
        stratify=sequence_table['recording_type'])
    train_table, val_table = train_test_split(
        development_table, test_size=0.25, random_state=SEED,
        stratify=development_table['recording_type'])

    # These lists now contain real recording IDs automatically.
    train_sequences = train_table['sequence_id'].tolist()
    val_sequences = val_table['sequence_id'].tolist()
    test_sequences = test_table['sequence_id'].tolist()
    train_df = df[df['sequence_id'].isin(train_sequences)].copy()
    val_df = df[df['sequence_id'].isin(val_sequences)].copy()
    test_df = df[df['sequence_id'].isin(test_sequences)].copy()

    assert set(train_sequences).isdisjoint(val_sequences)
    assert set(train_sequences).isdisjoint(test_sequences)
    assert set(val_sequences).isdisjoint(test_sequences)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    for name, part in [('train', train_df), ('validation', val_df), ('test', test_df)]:
        assert part['fall_target'].nunique() == 2
        print(name, ':', part['sequence_id'].nunique(), 'recordings;', len(part), 'windows')
        print(part['fall_target'].value_counts().sort_index().to_dict())
    split_ids = pd.concat([
        train_table.assign(partition='train'), val_table.assign(partition='validation'),
        test_table.assign(partition='test')], ignore_index=True)
    split_ids.to_csv(output_dir / 'split_sequences.csv', index=False)
    print('Assigned rows:', len(train_df) + len(val_df) + len(test_df))
    print(split_ids.groupby(['partition', 'recording_type']).size())


    # Draw two focused plots, as in the visualization lessons.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=train_df, x='fall_target', ax=axes[0])
    axes[0].set_title('Training window labels')
    sns.boxplot(data=train_df, x='fall_target', y='hip_y_speed_h_s_mean', ax=axes[1])
    axes[1].set_title('Training hip speed by target')
    plt.tight_layout()
    plt.savefig(output_dir / "training_windows.png", bbox_inches="tight")
    plt.close()
    print('Training positive-window fraction:', round(train_df['fall_target'].mean(), 3))


    # Separate the measurements from the answers.
    X_train = train_df[feature_columns].copy()
    y_train = train_df['fall_target'].copy()
    X_val = val_df[feature_columns].copy()
    y_val = val_df['fall_target'].copy()
    training_medians = X_train.median()
    assert training_medians.notna().all(), 'A training feature is entirely missing; review it.'
    X_train_imputed = X_train.fillna(training_medians)
    X_val_imputed = X_val.fillna(training_medians)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_val_scaled = scaler.transform(X_val_imputed)
    print('Remaining training NaNs:', X_train_imputed.isnull().sum().sum())
    print('Remaining validation NaNs:', X_val_imputed.isnull().sum().sum())
    print('Scaled training shape:', X_train_scaled.shape)


    # Train only on training measurements and labels.
    logreg = LogisticRegression(max_iter=1000, random_state=SEED)
    logreg.fit(X_train_scaled, y_train)
    y_pred_logreg = logreg.predict(X_val_scaled)
    y_score_logreg = logreg.predict_proba(X_val_scaled)[:, 1]
    print(classification_report(y_val, y_pred_logreg, labels=[0, 1], zero_division=0))
    cm = confusion_matrix(y_val, y_pred_logreg, labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Fall event'], yticklabels=['Negative', 'Fall event'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('First Logistic Regression: validation')
    plt.tight_layout()
    plt.savefig(output_dir / "logistic_validation.png", bbox_inches="tight")
    plt.close()


    dummy_metrics = evaluate(y_val, np.zeros(len(y_val), dtype=int), np.zeros(len(y_val)))
    print('Always-negative reference on validation:')
    print(pd.Series(dummy_metrics).to_string())
    print('It has zero fall-window recall even when its accuracy is high.')


    models = {
        'Logistic Regression': make_model(LogisticRegression(max_iter=1000, random_state=SEED), True),
        'Weighted Logistic Regression': make_model(LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED), True),
        'Decision Tree': make_model(DecisionTreeClassifier(max_depth=4, random_state=SEED)),
        'Random Forest': make_model(RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight='balanced', random_state=SEED, n_jobs=1)),
        'Gradient Boosting': make_model(GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED))
    }


    # Train one model at a time.
    models['Logistic Regression'].fit(X_train, y_train)
    models['Gradient Boosting'].fit(X_train, y_train)
    models['Random Forest'].fit(X_train, y_train)
    print('Trained Logistic Regression, Gradient Boosting, and Random Forest.')


    # Train the extra comparisons and collect the validation scores.
    models['Weighted Logistic Regression'].fit(X_train, y_train)
    models['Decision Tree'].fit(X_train, y_train)
    baseline_rows = [{'model': 'Always negative', **dummy_metrics}]
    for name, model in models.items():
        scores = model.predict_proba(X_val)[:, 1]
        baseline_rows.append({'model': name, **evaluate(y_val, model.predict(X_val), scores)})
    baseline_results = pd.DataFrame(baseline_rows)
    baseline_results.to_csv(output_dir / 'validation_baselines.csv', index=False)
    print(baseline_results.round(3).to_string(index=False))


    # Build group-aware folds once, check them, and reuse them for every model.
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_train, y_train, groups=train_df['sequence_id']))
    fold_assignments = []
    for fold_number, (fit_idx, hold_idx) in enumerate(folds, start=1):
        fit_groups = set(train_df.iloc[fit_idx]['sequence_id'])
        hold_groups = set(train_df.iloc[hold_idx]['sequence_id'])
        assert fit_groups.isdisjoint(hold_groups)
        assert y_train.iloc[fit_idx].nunique() == 2 and y_train.iloc[hold_idx].nunique() == 2
        for seq in sorted(hold_groups):
            fold_assignments.append({'fold': fold_number, 'held_out_sequence': seq})
    pd.DataFrame(fold_assignments).to_csv(output_dir / 'cv_fold_sequences.csv', index=False)
    cv_rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=folds,
            scoring={'ap': 'average_precision', 'recall': 'recall', 'f1': 'f1'}, error_score='raise')
        cv_rows.append({'model': name,
            'AP_mean': scores['test_ap'].mean(), 'AP_std': scores['test_ap'].std(),
            'recall_mean': scores['test_recall'].mean(), 'f1_mean': scores['test_f1'].mean()})
    cv_results = pd.DataFrame(cv_rows)
    cv_results.to_csv(output_dir / 'grouped_cv_baselines.csv', index=False)
    print(cv_results.round(3).to_string(index=False))


    # Define families using only the approved feature names.
    motion = [c for c in feature_columns if '_speed_' in c or '_accel_' in c]
    quality = [c for c in feature_columns if c.startswith('kp_visible_frac') or c in ['raw_missing_frac', 'ground_known_frac']]
    geometry = [c for c in feature_columns if c not in motion + quality and not c.startswith('ground_')]
    reduced = [c for c in geometry + motion if c.endswith('_mean')]
    ablation_specs = [
        ('All features / median', feature_columns, 'median'),
        ('All features / mean', feature_columns, 'mean'),
        ('Geometry and posture', geometry, 'median'),
        ('Motion only', motion, 'median'),
        ('Geometry plus motion', geometry + motion, 'median'),
        ('Without quality/missingness', [c for c in feature_columns if c not in quality], 'median'),
        ('Predefined reduced means', reduced, 'median')]
    ablation_rows = []
    for name, columns, strategy in ablation_specs:
        candidate = make_model(LogisticRegression(max_iter=1000, random_state=SEED), True, strategy)
        candidate.fit(train_df[columns], y_train)
        score = candidate.predict_proba(val_df[columns])[:, 1]
        ablation_rows.append({'experiment': name, 'feature_count': len(columns),
            **evaluate(y_val, candidate.predict(val_df[columns]), score)})
    ablation_results = pd.DataFrame(ablation_rows)
    ablation_results.to_csv(output_dir / 'validation_ablations.csv', index=False)
    print(ablation_results.round(3).to_string(index=False))

    full_train = train_df[~train_df['is_partial_window']]
    full_val = val_df[~val_df['is_partial_window']]
    partial_rows = []
    for name, fit_data in [('Full plus partial training', train_df), ('Full-only training', full_train)]:
        candidate = make_model(LogisticRegression(max_iter=1000, random_state=SEED), True)
        candidate.fit(fit_data[feature_columns], fit_data['fall_target'])
        scores = candidate.predict_proba(full_val[feature_columns])[:, 1]
        partial_rows.append({'experiment': name, 'evaluation': 'same full validation windows',
            **evaluate(full_val['fall_target'], candidate.predict(full_val[feature_columns]), scores)})
    partial_results = pd.DataFrame(partial_rows)
    partial_results.to_csv(output_dir / 'partial_window_comparison.csv', index=False)
    print(partial_results.round(3).to_string(index=False))
    partial_val = val_df[val_df['is_partial_window']]
    print('Partial validation windows:', len(partial_val), '; positives:', partial_val['fall_target'].sum())
    if len(partial_val):
        print('Logistic false positives on partial validation windows:',
              int(models['Logistic Regression'].predict(partial_val[feature_columns]).sum()))


    # Freeze selection before touching test features or predictions.
    ranked = baseline_results[baseline_results['model'] != 'Always negative'].sort_values(
        ['average_precision', 'f1', 'model'], ascending=[False, False, True])
    selected_name = ranked.iloc[0]['model']
    selected_model = models[selected_name]
    val_scores = selected_model.predict_proba(X_val)[:, 1]
    threshold_rows = []
    for threshold in sorted(set([0.0, 0.5, 1.0] + val_scores.tolist())):
        predicted = (val_scores >= threshold).astype(int)
        threshold_rows.append({'threshold': threshold, **evaluate(y_val, predicted, val_scores)})
    threshold_results = pd.DataFrame(threshold_rows).sort_values(
        ['f1', 'recall', 'precision', 'threshold'], ascending=[False, False, False, False])
    selected_threshold = float(threshold_results.iloc[0]['threshold'])
    threshold_results.to_csv(output_dir / 'validation_thresholds.csv', index=False)
    print('Selected model:', selected_name)
    print('Selected prediction threshold:', selected_threshold)
    print(threshold_results.head(5).round(3).to_string(index=False))
    fpr, tpr, _ = roc_curve(y_val, val_scores)
    precision, recall, _ = precision_recall_curve(y_val, val_scores)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr)
    axes[0].set(xlabel='False-positive rate', ylabel='Recall', title='Validation ROC')
    axes[1].plot(recall, precision)
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Validation precision–recall')
    plt.tight_layout()
    plt.savefig(output_dir / "validation_curves.png", bbox_inches="tight")
    plt.close()


    # Evaluate the already-selected pipeline and threshold on held-out recordings.
    X_test = test_df[feature_columns].copy()
    y_test = test_df['fall_target'].copy()
    test_scores = selected_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_scores >= selected_threshold).astype(int)
    test_metrics = evaluate(y_test, test_predictions, test_scores)
    posture_config = None
    if 'state_at_end' in df:
        known_states = ['NORMAL', 'FALLING', 'FALLEN', 'RECOVERED']
        partitions = [part.loc[part.state_at_end.isin(known_states)] for part in (train_df, val_df, test_df)]
        labels = [part.state_at_end.eq('FALLEN').astype(int) for part in partitions]
        if all(label.nunique() == 2 for label in labels):
            posture_model = make_model(RandomForestClassifier(
                n_estimators=100, min_samples_leaf=2, class_weight='balanced', random_state=SEED,
            ))
            posture_model.fit(partitions[0][feature_columns], labels[0])
            val_posture = posture_model.predict_proba(partitions[1][feature_columns])[:, 1]
            precision, recall, thresholds = precision_recall_curve(labels[1], val_posture)
            eligible = np.flatnonzero(precision[:-1] >= 0.80)
            if eligible.size:
                best = max(eligible, key=lambda i: (recall[i], precision[i], thresholds[i]))
                cutoff = float(thresholds[best])
                test_posture = posture_model.predict_proba(partitions[2][feature_columns])[:, 1]
                posture_config = {
                    'threshold': cutoff,
                    'target': 'Fallen annotation at window end',
                    'test_metrics': evaluate(labels[2], (test_posture >= cutoff).astype(int), test_posture),
                }
                joblib.dump(posture_model, output_dir / 'fallen_posture.joblib')
    print('Final test model:', selected_name)
    print(pd.Series(test_metrics).to_string())
    print(classification_report(y_test, test_predictions, labels=[0, 1], zero_division=0))
    pd.DataFrame([{'model': selected_name, 'threshold': selected_threshold, **test_metrics}]).to_csv(
        output_dir / 'final_test_metrics.csv', index=False)
    sns.heatmap(confusion_matrix(y_test, test_predictions, labels=[0, 1]), annot=True, fmt='d',
                cmap='Blues', xticklabels=['Negative', 'Fall event'], yticklabels=['Negative', 'Fall event'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Final held-out test')
    plt.tight_layout()
    plt.savefig(output_dir / "held_out_test.png", bbox_inches="tight")
    plt.close()


    # Save detailed predictions so the team can locate the original frames.
    test_results = test_df[keys + ['start_frame', 'end_frame', 'fall_target', 'is_partial_window']].copy()
    test_results['fall_score'] = test_scores
    test_results['prediction'] = test_predictions
    test_results['false_positive'] = ((test_results['fall_target'] == 0) & (test_results['prediction'] == 1)).astype(int)
    test_results['false_negative'] = ((test_results['fall_target'] == 1) & (test_results['prediction'] == 0)).astype(int)
    test_results['detected_positive_window'] = ((test_results['fall_target'] == 1) & (test_results['prediction'] == 1)).astype(int)
    test_results.to_csv(output_dir / 'test_window_predictions.csv', index=False)
    per_sequence = test_results.groupby('sequence_id').agg(
        windows=('fall_target', 'size'), positive_windows=('fall_target', 'sum'),
        detected_positive_windows=('detected_positive_window', 'sum'),
        false_positives=('false_positive', 'sum'), false_negatives=('false_negative', 'sum'))
    per_sequence.to_csv(output_dir / 'test_per_sequence.csv')
    print(per_sequence.to_string())
    fall_sequences = per_sequence[per_sequence['positive_windows'] > 0]
    covered = int((fall_sequences['detected_positive_windows'] > 0).sum())
    print('Positive-window sequence coverage proxy:', covered, '/', len(fall_sequences))
    print('Windows to review:\n', test_results[(test_results['false_positive'] == 1) |
        (test_results['false_negative'] == 1)].to_string(index=False))


    # Save the fitted model, ordered features, configuration, and example input/output.
    joblib.dump(selected_model, output_dir / 'fall_classifier.joblib')
    file_hash = hashlib.sha256((windows_path).read_bytes()).hexdigest()
    config = {
        'model_version': 'stage4-dual-v2' if posture_config else 'stage4-baseline-v1', 'selected_model': selected_name,
        'threshold': selected_threshold, 'class_mapping': {'0': 'Negative event window', '1': 'Fall event'},
        'feature_columns': feature_columns, 'window_frames': 30, 'stride_frames': 15,
        'minimum_falling_frames': 15, 'split_seed': SEED, 'grouping': 'sequence_id',
        'fit_partition': 'train only; validation used for model and threshold selection',
        'target': 'At least 15 annotated falling-transition frames; post-fall lying can be negative',
        'missing_values': 'null input becomes NaN; pipeline uses training medians',
        'source_csv_sha256': file_hash,
        'runtime': {'python': platform.python_version(), 'pandas': pd.__version__,
            'numpy': np.__version__, 'scikit-learn': sklearn.__version__, 'joblib': joblib.__version__},
        'not_finally_verified': ['visual RGB/annotation alignment', 'excluded-window fall coverage',
            'tied dominant-state label review', 'subject independence',
            'timed event matching and false alarms per hour', 'deployment operating target'],
        'test_metrics': test_metrics}
    if posture_config is not None:
        config['fallen_posture'] = posture_config
    (output_dir / 'model_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (output_dir / 'feature_columns.json').write_text(json.dumps(feature_columns, indent=2), encoding='utf-8')
    example_input = json.loads(X_test.iloc[0].to_json())
    example_output = {'prediction': int(test_predictions[0]), 'fall_score': float(test_scores[0]),
                      'threshold': selected_threshold, 'model_version': config['model_version']}
    (output_dir / 'example_input.json').write_text(json.dumps(example_input, indent=2), encoding='utf-8')
    (output_dir / 'example_output.json').write_text(json.dumps(example_output, indent=2), encoding='utf-8')
    # Verify that the saved package reproduces the same example score.
    result = FallClassifier(output_dir).predict(example_input)
    if not np.isclose(result['fall_score'], example_output['fall_score']):
        raise RuntimeError("Saved model did not reproduce the example score.")
    if int(result['prediction'] == 'Fall') != example_output['prediction']:
        raise RuntimeError("Saved threshold did not reproduce the example prediction.")
    print('Saved and verified model package in:', output_dir.resolve())


def main():
    parser = argparse.ArgumentParser(description="Train the temporal fall classifier.")
    parser.add_argument("--windows", type=Path, required=True, help="Labeled pose-window CSV")
    parser.add_argument("--definitions", type=Path, required=True, help="Ordered feature definitions CSV")
    parser.add_argument("--feature-list", type=Path, help="Check the team JSON allowlist against the definitions")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    for path in (args.windows, args.definitions, args.feature_list):
        if path is not None and not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    train(args.windows, args.definitions, args.output, args.feature_list)


if __name__ == "__main__":
    main()
