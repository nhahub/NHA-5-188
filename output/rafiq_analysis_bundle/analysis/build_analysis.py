"""Execute the analysis cells and save a portable, populated Jupyter notebook.

Run from the repository: python analysis/build_analysis.py
Model training is delegated to the existing, unchanged Stage 4 implementation.
"""
from pathlib import Path
import base64
import contextlib
import io
import json
import traceback

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def section(title, prose, code):
    CELLS.append((title, prose, code.strip()))


def render_markdown(prose):
    """Render the limited Markdown used in this report without external packages."""
    import html
    import re
    paragraphs=[]
    for block in prose.strip().split('\n\n'):
        escaped=html.escape(block.strip())
        escaped=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',escaped)
        escaped=re.sub(r'`([^`]+)`',r'<code>\1</code>',escaped)
        if escaped.startswith('## '): paragraphs.append('<h3>'+escaped[3:]+'</h3>')
        elif escaped.startswith('# '): paragraphs.append('<h2>'+escaped[2:]+'</h2>')
        else: paragraphs.append('<p>'+escaped+'</p>')
    return '\n'.join(paragraphs)


section("1. Research question and reproducibility", """
# Rafiq: pose features and fall detection
**Question:** Which pose measurements distinguish falling transitions, and how reliably does the classifier transfer to held-out recordings?

This analysis uses the project's actual Stage 3 handoff. One row is an overlapping temporal window, not a person or an independent fall. The original Stage 4 training code defines the experiment. We rerun it without tuning on test results. The test split already appears in the historical notebook, so this is a reproduced benchmark, not a newly blinded external validation.

**Reading path:** data and target audit → feature behavior → grouped model comparison → frozen test evaluation → error analysis and limitations. The historical notebook and current run are explicitly separated.
""", r'''
from pathlib import Path
import sys, json, hashlib, platform, subprocess, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, sklearn
from scipy.stats import mannwhitneyu
from sklearn.metrics import (confusion_matrix, average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, precision_score, recall_score)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

try:
    display
except NameError:
    from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/stage3/pose_windows_labeled_final.csv').exists())
OUT = ROOT/'analysis'
FIG = OUT/'figures'
TABLE = OUT/'tables'
RESULTS = OUT/'model_results'
for folder in [FIG, TABLE, RESULTS]: folder.mkdir(parents=True, exist_ok=True)
SEED = 42
# Set True to retrain with your current environment. Existing results retain their recorded versions.
RETRAIN = False
if RETRAIN or not (RESULTS/'model_config.json').exists():
    command = [sys.executable, '-m', 'fall_detection.train', '--windows', 'data/stage3/pose_windows_labeled_final.csv',
        '--definitions', 'data/stage3/feature_definitions 2.csv', '--feature-list', 'data/stage3/feature_columns 2.json',
        '--output', str(RESULTS)]
    with (RESULTS/'training.log').open('w', encoding='utf8') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
df = pd.read_csv(ROOT/'data/stage3/pose_windows_labeled_final.csv')
features = json.loads((ROOT/'data/stage3/feature_columns 2.json').read_text())
definitions = pd.read_csv(ROOT/'data/stage3/feature_definitions 2.csv')
config = json.loads((RESULTS/'model_config.json').read_text())
assert hashlib.sha256((ROOT/'data/stage3/pose_windows_labeled_final.csv').read_bytes()).hexdigest() == config['source_csv_sha256']
splits = pd.read_csv(RESULTS/'split_sequences.csv')
df = df.merge(splits[['sequence_id','partition']], on='sequence_id', how='left', validate='many_to_one')
train = df[df.partition.eq('train')].copy()
val = df[df.partition.eq('validation')].copy()
test = df[df.partition.eq('test')].copy()
model = joblib.load(RESULTS/'fall_classifier.joblib')
pred = pd.read_csv(RESULTS/'test_window_predictions.csv')
threshold = config['threshold']
TEAL, CORAL, NAVY, GOLD = '#087f8c', '#df6049', '#142d43', '#d8a534'
sns.set_theme(style='whitegrid', font='Arial', rc={'axes.spines.top':False,'axes.spines.right':False})
plt.rcParams.update({'figure.dpi':120, 'savefig.dpi':180, 'axes.titleweight':'bold', 'axes.titlecolor':NAVY})
def savefig(name, fig):
    fig.savefig(FIG/f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(FIG/f'{name}.svg', bbox_inches='tight', facecolor='white')
    display(fig)
    plt.close(fig)
def table(name, data):
    data.to_csv(TABLE/f'{name}.csv', index=False)
    display(data)
print('Training runtime:', config['runtime'])
print('Analysis runtime:', platform.python_version(), 'sklearn', sklearn.__version__)
print('Source SHA256:', config['source_csv_sha256'])
''')

section("2. Dataset inventory and target semantics", """
## What the model sees
The 30/15/15 policy means **30 frames per full window, 15 frames between starts, and at least 15 annotated falling-transition frames for a positive label**. A negative event window may contain a person already lying down. The 83 predictors come from an explicit allowlist. Annotation counts, state labels, IDs and window metadata never enter the model.

The Week 1 table is a different frame-level prototype and is not pooled with the temporal pose features. Counts below describe retained windows only; raw keypoints and excluded-window audit exports are absent.
""", r'''
keys = ['sequence_id','camera_id','person_id','window_id']
checks = {
    '83 unique approved features': len(features)==len(set(features))==83,
    'Definitions match ordered allowlist': definitions.feature.tolist()==features,
    'Every feature numeric': all(pd.api.types.is_numeric_dtype(df[c]) for c in features),
    'No infinite feature values': not np.isinf(df[features].to_numpy()).any(),
    'Unique window keys': not df.duplicated(keys).any(),
    'Binary target valid': df.fall_target.isin([0,1]).all(),
    'Event rule matches annotations': df.fall_target.eq(df.state_falling_frames.ge(15).astype(int)).all(),
    'Every sequence assigned once': splits.sequence_id.is_unique and df.partition.notna().all(),
    'Train/validation/test disjoint': all(set(a.sequence_id).isdisjoint(b.sequence_id) for a,b in [(train,val),(train,test),(val,test)]),
}
assert all(checks.values()), checks
table('audit_checks', pd.DataFrame({'check':checks.keys(),'passed':checks.values()}))
week1 = pd.read_csv(ROOT/'data/week1/urfall_cleaned.csv')
table('dataset_inventory', pd.DataFrame([
    {'dataset':'Week 1 prototype','rows':len(week1),'columns':week1.shape[1],'unit':'Frame','used_for_stage4':False},
    {'dataset':'Stage 3 pose windows','rows':len(df),'columns':len(df.columns)-1,'unit':'Temporal window','used_for_stage4':True}]))
overview = {'windows':len(df), 'sequences':df.sequence_id.nunique(), 'predictors':len(features),
    'positive_windows':int(df.fall_target.sum()), 'negative_windows':int(df.fall_target.eq(0).sum()),
    'partial_windows':int(df.is_partial_window.sum()), 'positive_rate':float(df.fall_target.mean()),
    'missing_cells':int(df[features].isna().sum().sum()), 'missing_rate':float(df[features].isna().mean().mean()),
    'duplicate_feature_rows':int(df[features].duplicated().sum()),
    'constant_features':int(df[features].nunique(dropna=True).le(1).sum())}
seq = df.groupby('sequence_id').agg(windows=('fall_target','size'), positive_windows=('fall_target','sum'))
seq['type'] = seq.index.str.split('-').str[0]
fig, axes = plt.subplots(1,3,figsize=(13,4))
for ax, labels, values, title in [
    (axes[0], ['ADL','Fall'], [int(seq.type.eq('adl').sum()),int(seq.type.eq('fall').sum())], '70 source sequences'),
    (axes[1], ['Negative','Fall event'], [overview['negative_windows'],overview['positive_windows']], '672 retained windows'),
    (axes[2], ['Accuracy','Fall recall'], [100*(1-df.fall_target.mean()),0], 'Always-negative baseline, all data')]:
    bars=ax.bar(labels, values, color=[TEAL,CORAL]); ax.set_title(title); ax.bar_label(bars,fmt='%.1f' if ax==axes[2] else '%d',padding=4)
    ax.set_ylim(0,max(values)*1.22); ax.set_ylabel('Percent' if ax==axes[2] else 'Count')
fig.tight_layout(); savefig('01_population',fig)
table('label_by_state',pd.crosstab(df.dominant_state_target,df.fall_target).reset_index())
unknown = df[df.fall_target.eq(1)&df.dominant_state_target.eq('UNKNOWN')]
table('label_review_cases',unknown[keys+['state_normal_frames','state_falling_frames','state_fallen_frames','fall_target']])
print('Positive windows with unknown dominant state:',len(unknown))
print('Partial-window positives:',int(df.loc[df.is_partial_window,'fall_target'].sum()))
print('Negative windows containing fallen frames:',int((df.fall_target.eq(0)&df.state_fallen_frames.gt(0)).sum()))
''')

section("3. Feature dictionary and data quality", """
## Explainable measurements, explicit missing values
Geometry describes box shape and position. Posture measures torso orientation. Motion features summarize velocities and acceleration. Quality describes visible keypoints and missing measurements. Horizontal-posture context comes from pose rules, independently of annotation-derived state columns.

Measurements use image-relative units, not metres. Vertical position and velocity increase downward. Missing values remain missing until a training-fitted imputer handles them. Extreme motion values may represent real movement, pose jitter or tracking errors; this table alone cannot distinguish the causes.
""", r'''
def family(c):
    if c.startswith('kp_visible_frac') or c in ['raw_missing_frac','ground_known_frac']: return 'Pose quality'
    if '_speed_' in c or '_accel_' in c: return 'Motion'
    if c.startswith('ground_'): return 'Horizontal context'
    if c.startswith('torso_'): return 'Torso posture'
    if c.startswith(('hip_y_n','head_y_n')): return 'Body position'
    return 'Box geometry'
dictionary=definitions.copy(); dictionary['family']=dictionary.feature.map(family)
dictionary['missing_count']=dictionary.feature.map(df[features].isna().sum())
dictionary['missing_percent']=100*dictionary.missing_count/len(df)
for name,series in [('minimum',df[features].min()),('median',df[features].median()),('maximum',df[features].max()),('unique_values',df[features].nunique())]:
    dictionary[name]=dictionary.feature.map(series)
table('feature_dictionary',dictionary)
family_counts=dictionary.groupby('family',sort=False).size().rename('features').reset_index()
table('feature_families',family_counts)
missing=pd.DataFrame({'feature':features, 'all_percent':df[features].isna().mean().values*100,
    'negative_percent':df.loc[df.fall_target.eq(0),features].isna().mean().values*100,
    'positive_percent':df.loc[df.fall_target.eq(1),features].isna().mean().values*100}).sort_values('all_percent',ascending=False)
table('missingness_by_class',missing)
fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].barh(family_counts.family,family_counts.features,color=TEAL); axes[0].set_title('83 approved predictors'); axes[0].set_xlabel('Feature count')
top=missing.head(10).set_index('feature')[['negative_percent','positive_percent']]
top.rename(columns={'negative_percent':'Negative','positive_percent':'Fall event'}).plot.barh(ax=axes[1],color=[TEAL,CORAL])
axes[1].set_title('Missingness by event label'); axes[1].set_xlabel('Missing values (%)'); axes[1].set_ylabel('')
fig.tight_layout(); savefig('02_features_missingness',fig)
table('quality_summary',pd.DataFrame([overview]))
table('partial_windows',df.groupby(['partition','is_partial_window']).agg(windows=('fall_target','size'), positives=('fall_target','sum')).reset_index())
''')

section("4. Feature separation, redundancy and trajectories", """
## Which measurements change during a fall?
Class comparisons below use **training windows only**. Rank-biserial effect size compares the observed fall and negative distributions: +1 means all observed fall values are higher, −1 means lower, and 0 means little rank separation. It is descriptive, not a causal effect. No independent-row significance test is claimed because windows overlap.

Correlations reveal repeated information across summaries. They do not justify dropping columns based on test performance. PCA is an unsupervised projection fitted on training data; apparent visual separation is not an evaluation metric.
""", r'''
effect_rows=[]
for c in features:
    pos=train.loc[train.fall_target.eq(1),c].dropna(); neg=train.loc[train.fall_target.eq(0),c].dropna()
    effect=2*mannwhitneyu(pos,neg).statistic/(len(pos)*len(neg))-1 if len(pos) and len(neg) else np.nan
    effect_rows.append({'feature':c,'family':family(c),'rank_biserial':effect,'absolute_effect':abs(effect),
        'negative_median':neg.median(),'positive_median':pos.median(),'negative_n':len(neg),'positive_n':len(pos)})
effects=pd.DataFrame(effect_rows).sort_values('absolute_effect',ascending=False)
table('training_effect_sizes',effects)
selected=['torso_angle_deg_mean','hip_y_speed_h_s_mean','box_ratio_mean','joint_speed_h_s_mean','kp_visible_frac_mean','ground_fraction_known']
fig,axes=plt.subplots(2,3,figsize=(13,8))
for ax,c in zip(axes.flat,selected):
    sns.boxplot(data=train,x='fall_target',y=c,ax=ax,color='#c9e4e5',showfliers=False)
    sns.stripplot(data=train,x='fall_target',y=c,ax=ax,color=NAVY,alpha=.3,jitter=.22,size=2)
    ax.set_title(c,fontsize=11); ax.set_xlabel(''); ax.set_xticks([0,1],['Negative','Fall event']); ax.set_ylabel(definitions.set_index('feature').loc[c,'units'])
fig.tight_layout(); savefig('03_feature_distributions',fig)
corr=train[features].corr(method='spearman')
pairs=[{'feature_a':a,'feature_b':b,'spearman':corr.loc[a,b]} for i,a in enumerate(features) for b in features[i+1:] if abs(corr.loc[a,b])>=.9]
pairs=pd.DataFrame(pairs).sort_values('spearman',key=abs,ascending=False)
table('high_correlations',pairs)
topnames=effects.head(14).feature.tolist()
fig,ax=plt.subplots(figsize=(10,8)); sns.heatmap(corr.loc[topnames,topnames],cmap='vlag',vmin=-1,vmax=1,center=0,ax=ax,square=True)
ax.set_title('Training Spearman correlation: 14 strongest univariate features'); fig.tight_layout(); savefig('04_correlations',fig)
fig,ax=plt.subplots(figsize=(10,5)); e=effects.head(12).iloc[::-1]
ax.barh(e.feature,e.rank_biserial,color=[TEAL if v>=0 else CORAL for v in e.rank_biserial]); ax.axvline(0,color=NAVY,lw=1)
ax.set(xlim=(-1,1),xlabel='Rank-biserial effect (fall minus negative)',title='Training features with the strongest class separation')
fig.tight_layout(); savefig('05_effect_sizes',fig)
imp=SimpleImputer(strategy='median'); scale=StandardScaler(); z=scale.fit_transform(imp.fit_transform(train[features])); pca=PCA(n_components=2).fit(z)
projection=pca.transform(z)
fig,ax=plt.subplots(figsize=(8,5))
for label,color in [(0,TEAL),(1,CORAL)]:
    mask=train.fall_target.to_numpy()==label; ax.scatter(projection[mask,0],projection[mask,1],c=color,alpha=.65,s=20,label='Fall event' if label else 'Negative')
ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)',title='Training-only PCA: descriptive projection'); ax.legend()
fig.tight_layout(); savefig('06_pca',fig)
print('Highly correlated feature pairs (|rho| >= .90):',len(pairs))
''')

section("5. Grouped evaluation and model comparison", """
## Keep every recording in one partition
Adjacent full windows share 15 of 30 frames. Randomly splitting rows would allow closely related measurements into both training and evaluation. The project instead stratifies recording IDs into 60% train, 20% validation, and 20% test. Subject IDs are unavailable (`person_id` is a tracking placeholder), so this does not establish independence between people.

The five classifiers use the same approved features and training-only preprocessing. Four grouped folds inside training provide a stability check. Model selection uses validation average precision, with F1 as a tiebreaker. The selected model's threshold maximizes validation F1. This operating rule is a research choice, not an agreed deployment target. **Average precision (AP)** is reported using sklearn's non-interpolated definition, not trapezoidal PR area.
""", r'''
split_summary=df.groupby('partition').agg(sequences=('sequence_id','nunique'),windows=('fall_target','size'),positive_windows=('fall_target','sum')).reindex(['train','validation','test']).reset_index()
table('split_summary',split_summary)
baseline=pd.read_csv(RESULTS/'validation_baselines.csv')
cv=pd.read_csv(RESULTS/'grouped_cv_baselines.csv')
table('validation_models',baseline)
table('training_grouped_cv',cv)
fig,axes=plt.subplots(1,2,figsize=(13,5))
b=baseline.iloc[::-1]; axes[0].barh(b.model,b.average_precision,color=[TEAL if n==config['selected_model'] else '#90a9ba' for n in b.model]); axes[0].set(xlim=(0,1),xlabel='Average precision',title='Validation model comparison')
c=cv.sort_values('AP_mean'); axes[1].barh(c.model,c.AP_mean,xerr=c.AP_std,color=TEAL,capsize=4); axes[1].set(xlim=(0,1.1),xlabel='Average precision, mean +/- fold SD',title='Four grouped folds within training')
fig.tight_layout(); savefig('07_model_comparison',fig)
thresholds=pd.read_csv(RESULTS/'validation_thresholds.csv').sort_values('threshold')
fig,ax=plt.subplots(figsize=(9,5))
for metric,color in [('precision',TEAL),('recall',CORAL),('f1',NAVY)]: ax.step(thresholds.threshold,thresholds[metric],where='post',label=metric.title(),color=color)
ax.axvline(threshold,color=GOLD,ls='--',label=f'Selected {threshold:.3f}'); ax.set(xlabel='Fall-score cutoff',ylabel='Validation metric',ylim=(0,1.05),title='Threshold selection uses validation only'); ax.legend()
fig.tight_layout(); savefig('08_threshold_tradeoff',fig)
''')

section("6. Feature ablations and model explanations", """
## Does the model use movement or pose quality?
The original logistic-regression ablations hold the learner fixed to compare feature sets. We also rerun those feature-family comparisons with the selected forest, using the unchanged training and validation partitions and a fixed 0.5 threshold. These are exploratory validation comparisons; the frozen test model stays unchanged.

Permutation importance measures the loss in validation AP when a column is shuffled. Correlated features can substitute for one another, and row shuffling breaks natural dependencies. Values describe sensitivity of this fitted model, not causal importance. Family permutations shuffle all columns in a family together to preserve their within-family relationships. Repeat standard deviations measure shuffle variation, not confidence intervals.
""", r'''
ablation=pd.read_csv(RESULTS/'validation_ablations.csv'); table('logistic_ablations',ablation)
family_map={name:[c for c in features if family(c)==name] for name in dictionary.family.unique()}
geometry=[c for c in features if family(c) in ['Box geometry','Torso posture','Body position']]
motion=family_map['Motion']; quality=family_map['Pose quality']
specs={'All 83':features,'Geometry + posture':geometry,'Motion only':motion,'No quality': [c for c in features if c not in quality],
    'Geometry + motion':geometry+motion, 'Reduced means':[c for c in geometry+motion if c.endswith('_mean')]}
forest_rows=[]
for name,cols in specs.items():
    candidate=clone(model).fit(train[cols],train.fall_target); score=candidate.predict_proba(val[cols])[:,1]; yhat=score>=.5
    forest_rows.append({'experiment':name,'features':len(cols),'average_precision':average_precision_score(val.fall_target,score),'recall':recall_score(val.fall_target,yhat),'f1':f1_score(val.fall_target,yhat)})
forest_ablation=pd.DataFrame(forest_rows); table('forest_ablations_validation',forest_ablation)
pi=permutation_importance(model,val[features],val.fall_target,n_repeats=12,scoring='average_precision',random_state=SEED,n_jobs=1)
importance=pd.DataFrame({'feature':features,'mean_ap_drop':pi.importances_mean,'shuffle_std':pi.importances_std}).sort_values('mean_ap_drop',ascending=False)
table('permutation_importance_validation',importance)
rng=np.random.default_rng(SEED); base_ap=average_precision_score(val.fall_target,model.predict_proba(val[features])[:,1]); group_rows=[]
for name,cols in family_map.items():
    losses=[]
    for repeat in range(25):
        perm=val[features].copy(); perm.loc[:,cols]=perm[cols].to_numpy()[rng.permutation(len(perm))]
        losses.append(base_ap-average_precision_score(val.fall_target,model.predict_proba(perm)[:,1]))
    group_rows.append({'family':name,'mean_ap_drop':np.mean(losses),'shuffle_std':np.std(losses)})
group_importance=pd.DataFrame(group_rows).sort_values('mean_ap_drop',ascending=False); table('family_permutation_validation',group_importance)
fig,axes=plt.subplots(1,2,figsize=(13,5))
i=importance.head(10).iloc[::-1]; axes[0].barh(i.feature,i.mean_ap_drop,xerr=i.shuffle_std,color=TEAL); axes[0].set(title='Individual feature sensitivity',xlabel='Validation AP drop after shuffling')
g=group_importance.iloc[::-1]; axes[1].barh(g.family,g.mean_ap_drop,xerr=g.shuffle_std,color=CORAL); axes[1].set(title='Feature-family sensitivity',xlabel='Validation AP drop after joint shuffling')
fig.tight_layout(); savefig('09_importance',fig)
fig,axes=plt.subplots(1,2,figsize=(13,5))
a=ablation.iloc[::-1]; axes[0].barh(a.experiment,a.average_precision,color=TEAL); axes[0].set(title='Logistic regression ablations',xlim=(0,1),xlabel='Validation average precision')
a=forest_ablation.iloc[::-1]; axes[1].barh(a.experiment,a.average_precision,color=CORAL); axes[1].set(title='Random forest ablations',xlim=(0,1),xlabel='Validation average precision')
fig.tight_layout(); savefig('10_ablations',fig)
''')

section("7. Frozen test results and uncertainty", """
## Report misses as clearly as successes
The current model and cutoff were fixed on validation before test scoring. Confusion counts refer to **windows**. Sequence coverage means at least one correctly detected positive window in a fall recording. It is not timed event matching, complete fall-event recall, or proof of performance on new people.

Uncertainty uses a stratified cluster bootstrap: resample the six fall sequences and eight ADL sequences with replacement, retaining every window within each sampled recording. This accounts for dependence within recordings, conditional on this fixed model and this small test cohort. Percentile intervals do not include retraining variability. Zero observed false positives produce a degenerate bootstrap interval, so we also show a Wilson interval for the fraction of ADL recordings with any false-positive window.
""", r'''
metrics=pd.read_csv(RESULTS/'final_test_metrics.csv'); table('current_test_results',metrics)
y=pred.fall_target.to_numpy(); score=pred.fall_score.to_numpy(); yh=pred.prediction.to_numpy()
assert np.array_equal(yh,(score>=threshold).astype(int))
cm=confusion_matrix(y,yh,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
sequence_results=pd.read_csv(RESULTS/'test_per_sequence.csv'); table('test_sequences',sequence_results)
fall_seq=sequence_results[sequence_results.positive_windows.gt(0)]; adl_seq=sequence_results[sequence_results.sequence_id.str.startswith('adl')]
coverage=int(fall_seq.detected_positive_windows.gt(0).sum()); false_adl=int(adl_seq.false_positives.gt(0).sum())
def wilson(k,n):
    z=1.959963984540054; p=k/n; den=1+z*z/n; centre=(p+z*z/(2*n))/den; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,centre-half),min(1,centre+half)
cluster_rows={s:pred.index[pred.sequence_id.eq(s)].to_numpy() for s in pred.sequence_id.unique()}
fall_ids=fall_seq.sequence_id.to_numpy(); adl_ids=adl_seq.sequence_id.to_numpy(); rng=np.random.default_rng(SEED)
boot=[]
for _ in range(2000):
    ids=list(rng.choice(fall_ids,len(fall_ids),replace=True))+list(rng.choice(adl_ids,len(adl_ids),replace=True))
    ix=np.concatenate([cluster_rows[s] for s in ids]); yy=y[ix]; pp=yh[ix]; ss=score[ix]
    boot.append([recall_score(yy,pp),precision_score(yy,pp,zero_division=0),f1_score(yy,pp),average_precision_score(yy,ss),roc_auc_score(yy,ss)])
ci=pd.DataFrame(np.quantile(boot,[.025,.975],axis=0).T,columns=['lower_95','upper_95'])
ci.insert(0,'metric',['recall','precision','f1','average_precision','roc_auc']); ci['estimate']=ci.metric.map(metrics.iloc[0]); table('cluster_bootstrap_intervals',ci)
sequence_ci=pd.DataFrame([{'measure':'Positive-window sequence coverage','successes':coverage,'total':len(fall_seq),'estimate':coverage/len(fall_seq),'lower_95':wilson(coverage,len(fall_seq))[0],'upper_95':wilson(coverage,len(fall_seq))[1]},
    {'measure':'ADL recording with any false-positive window','successes':false_adl,'total':len(adl_seq),'estimate':false_adl/len(adl_seq),'lower_95':wilson(false_adl,len(adl_seq))[0],'upper_95':wilson(false_adl,len(adl_seq))[1]}])
table('sequence_wilson_intervals',sequence_ci)
fig,axes=plt.subplots(1,3,figsize=(14,4.5))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=axes[0],xticklabels=['Negative','Fall event'],yticklabels=['Negative','Fall event']); axes[0].set(title='Frozen test confusion matrix',xlabel='Predicted',ylabel='Actual')
p,r,_=precision_recall_curve(y,score); axes[1].step(r,p,where='post',color=TEAL,label=f'AP {average_precision_score(y,score):.3f}'); axes[1].axhline(y.mean(),color='#888888',ls='--',label=f'Prevalence {y.mean():.3f}'); axes[1].scatter([tp/(tp+fn)],[tp/(tp+fp)],color=CORAL,zorder=3); axes[1].set(xlabel='Recall',ylabel='Precision',title='Test precision-recall',xlim=(0,1.02),ylim=(0,1.05)); axes[1].legend()
fpr,tpr,_=roc_curve(y,score); axes[2].plot(fpr,tpr,color=TEAL,label=f'AUC {roc_auc_score(y,score):.3f}'); axes[2].plot([0,1],[0,1],ls='--',color='#888888'); axes[2].set(xlabel='False-positive rate',ylabel='Recall',title='Test ROC'); axes[2].legend()
fig.tight_layout(); savefig('11_test_performance',fig)
fig,ax=plt.subplots(figsize=(9,4.5)); ax.bar(fall_seq.sequence_id,fall_seq.detected_positive_windows,color=TEAL,label='Detected positive windows'); ax.bar(fall_seq.sequence_id,fall_seq.false_negatives,bottom=fall_seq.detected_positive_windows,color=CORAL,label='Missed positive windows'); ax.set(ylabel='Positive windows',title=f'All {len(fall_seq)} fall recordings contain a detection; {int(fn)} windows are missed'); ax.legend()
fig.tight_layout(); savefig('12_sequence_errors',fig)
''')

section("8. Error localization and subgroup checks", """
## Turn errors into reviewable evidence
The table gives exact sequence IDs and frame ranges for every false negative and false positive. Labels close to the 15-frame boundary and pose visibility are review clues, not verified explanations. Raw video and skeleton overlays are required to establish why an error occurred.

The trajectories use the end frame of each aggregated window. They are not frame-level speed traces and cannot establish detection delay in seconds. Quality subgroups use the training median visibility as a fixed cutoff. Their tiny positive counts limit interpretation.
""", r'''
review=pred.merge(df[keys+['state_falling_frames','dominant_state_target','kp_visible_frac_mean','raw_missing_frac','torso_angle_deg_mean','hip_y_speed_h_s_mean']],on=keys,validate='one_to_one')
errors=review[review.fall_target.ne(review.prediction)].copy(); errors['score_margin']=errors.fall_score-threshold
table('error_windows',errors)
cut=train.kp_visible_frac_mean.median()
scored=pred.merge(df[keys+['kp_visible_frac_mean']],on=keys,validate='one_to_one')
subgroups={'All test':np.ones(len(scored),dtype=bool),'Full windows':~scored.is_partial_window,'Partial tails':scored.is_partial_window,
    'Lower pose visibility':scored.kp_visible_frac_mean.lt(cut),'Higher pose visibility':scored.kp_visible_frac_mean.ge(cut)}
rows=[]
for name,mask in subgroups.items():
    part=scored[mask]; positives=int(part.fall_target.sum()); positives_found=int(((part.fall_target==1)&(part.prediction==1)).sum())
    rows.append({'subgroup':name,'windows':len(part),'positive_windows':positives,'false_positives':int(((part.fall_target==0)&(part.prediction==1)).sum()),'misses':positives-positives_found,'recall':positives_found/positives if positives else np.nan})
table('test_subgroups',pd.DataFrame(rows))
chosen=errors.sequence_id.value_counts().index[0] if len(errors) else fall_ids[0]
trace=review[review.sequence_id.eq(chosen)].sort_values('end_frame')
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
axes[0].plot(trace.end_frame,trace.fall_score,'o-',color=TEAL,label='Fall score'); axes[0].axhline(threshold,color=CORAL,ls='--',label=f'Cutoff {threshold:.3f}'); axes[0].set(ylabel='Model score',ylim=(0,1),title=f'{chosen}: aggregated windows and missed transitions'); axes[0].legend()
axes[1].plot(trace.end_frame,trace.hip_y_speed_h_s_mean,'o-',color=NAVY); axes[1].set_ylabel('Hip speed\n(image heights/s)')
axes[2].plot(trace.end_frame,trace.kp_visible_frac_mean,'o-',color=TEAL); axes[2].set(ylabel='Visible keypoint fraction',xlabel='Window end frame')
for ax in axes:
    for row in trace.itertuples():
        if row.fall_target==1: ax.axvspan(row.start_frame,row.end_frame,color=CORAL,alpha=.07)
fig.tight_layout(); savefig('13_error_timeline',fig)
print('Shaded spans are annotated positive windows; their overlap increases shading.')
''')

section("9. Historical results, limitations and judge questions", """
## What can we defend?
The original notebook stores an earlier Random Forest result. The current run uses the checked-in Python trainer and locally available libraries. Although the visible hyperparameters and sequence split policy agree, the original fitted model, environment and source hash are unavailable. The discrepancy remains unresolved. Do not combine the historical threshold with current scores or select whichever test result looks better.

**Judge question: Why not accuracy alone?** Only 61 of 672 windows are positive. Predicting every window negative already yields 90.9% accuracy and zero fall recall.

**Why use motion?** Feature comparisons, validation ablations and permutation sensitivity test whether temporal measurements add signal beyond posture. They also test whether quality proxies drive decisions.

**Did you detect every fall?** Every one of six test fall recordings includes at least one correctly detected positive window. Several annotated positive windows are missed. This is sequence coverage, not complete event detection or clinical validation.

**What would improve confidence?** Review annotation/video alignment and excluded windows; collect subject identifiers and independent camera recordings; evaluate timed events, alert latency and false alarms per hour with real timestamps. Define the acceptable recall/false-alert tradeoff before tuning the operating threshold on new development data.

**What is unavailable?** Raw frames/keypoints, full exclusion logs, reliable subject identity, aligned event timestamps and deployment notification logs. This analysis cannot reconstruct pose-estimation accuracy, excluded-event coverage, false alarms per hour or end-to-end alert delay from the retained feature CSV.
""", r'''
# Transcribe only results verified in the stored notebook outputs, retaining provenance.
historical={'run':'Historical notebook output','threshold':0.37958388818521394,'accuracy':140/145,'precision':11/12,'recall':11/15,'f1':22/27,'average_precision':.902428,'roc_auc':.978974,'false_positives':1,'false_negatives':4}
current={'run':'Current checked-in trainer',**{k:metrics.iloc[0][k] for k in historical if k!='run'}}
comparison=pd.DataFrame([historical,current]); table('historical_vs_current',comparison)
print('Historical source: notebooks/stage4_fall_classification (1).ipynb, saved final-test outputs.')
print('Historical dataset hash and dependency versions are not available; cause of discrepancy is unconfirmed.')
manifest={'analysis_date':'2026-12-03','source_sha256':config['source_csv_sha256'],'training_runtime':config['runtime'],
    'analysis_runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
    'seed':SEED,'bootstrap_repeats':2000,'permutation_repeats':12,'family_permutation_repeats':25,
    'test_previously_visible':True,'test_tuning_performed':False,'overview':overview,'threshold':threshold,
    'test_metrics':config['test_metrics'],'sequence_coverage':{'detected':coverage,'total':len(fall_seq)},
    'historical_result_status':'Stored notebook output; original fitted artifact and runtime unavailable'}
(OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
deck_data={'overview':overview,'metrics':metrics.to_dict('records')[0], 'split':split_summary.to_dict('records'),
    'families':family_counts.to_dict('records'),'missing':missing.head(6).to_dict('records'),
    'effects':effects.head(8).to_dict('records'),'models':baseline.to_dict('records'),'cv':cv.to_dict('records'),
    'ablation':ablation.to_dict('records'),'forest_ablation':forest_ablation.to_dict('records'),
    'importance':group_importance.to_dict('records'),'cm':cm.tolist(),'sequences':fall_seq.to_dict('records'),
    'ci':ci.to_dict('records'),'sequence_ci':sequence_ci.to_dict('records'),'historical':historical,
    'thresholds':thresholds.to_dict('records'),'errors':errors.replace({np.nan:None}).to_dict('records')}
(OUT/'deck_data.json').write_text(json.dumps(deck_data,indent=2,default=float),encoding='utf8')
print('Saved reproducible tables, figures, fitted model, split IDs and provenance manifest.')
''')


def main():
    import os
    import pandas as pd
    from matplotlib.figure import Figure
    os.chdir(ROOT)
    cells=[]
    namespace={'__name__':'__main__'}
    for count,(title,prose,code) in enumerate(CELLS,1):
        outputs=[]
        def display(value):
            if isinstance(value, Figure):
                buf=io.BytesIO(); value.savefig(buf,format='png',bbox_inches='tight',dpi=110)
                data={'image/png':base64.b64encode(buf.getvalue()).decode(),'text/plain':'<Matplotlib figure>'}
            elif isinstance(value,pd.DataFrame):
                data={'text/html':value.to_html(index=False,float_format=lambda v:f'{v:.4f}'),'text/plain':value.to_string(index=False)}
            else:
                data={'text/plain':str(value)}
            outputs.append({'output_type':'display_data','metadata':{},'data':data})
        namespace['display']=display
        stream=io.StringIO()
        print(f'Executing {title}',flush=True)
        with contextlib.redirect_stdout(stream):
            exec(compile(code,f'<analysis cell {count}>','exec'),namespace)
        if stream.getvalue(): outputs.insert(0,{'output_type':'stream','name':'stdout','text':stream.getvalue()})
        cells.extend([{'cell_type':'markdown','metadata':{},'source':prose.strip()},
            {'cell_type':'code','metadata':{},'source':code,'execution_count':count,'outputs':outputs}])
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':platform_version()}},'nbformat':4,'nbformat_minor':4}
    path=ROOT/'notebooks/judges_data_analysis.ipynb'
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False),encoding='utf8')
    # Portable report: notebook narrative, executed tables and embedded images.
    import html
    parts=['<!doctype html><html><head><meta charset="utf-8"><title>Rafiq analysis</title><style>body{font:17px Arial;color:#142d43;max-width:1100px;margin:50px auto;padding:0 30px;line-height:1.6}h1{font-size:40px}h2{margin-top:50px}img{max-width:100%}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#e7f1f2}pre{white-space:pre-wrap;background:#f2f5f7;padding:18px}details{margin:20px 0}p{white-space:pre-line}a{color:#087f8c}</style></head><body><h1>Rafiq: pose features and model evidence</h1><p>Executed analysis · 3 December 2026</p>']
    for title,prose,code in CELLS:
        index=next(i for i,c in enumerate(cells) if c['cell_type']=='code' and c['source']==code)
        parts.append(f'<h2>{html.escape(title)}</h2>'+render_markdown(prose))
        parts.append(f'<details><summary>Reproducible Python</summary><pre>{html.escape(code)}</pre></details>')
        for output in cells[index]['outputs']:
            data=output.get('data',{})
            if 'image/png' in data: parts.append('<img src="data:image/png;base64,'+data['image/png']+'">')
            elif 'text/html' in data: parts.append('<details><summary>Analysis table</summary>'+data['text/html']+'</details>')
            elif 'text' in output: parts.append('<pre>'+html.escape(output['text'])+'</pre>')
    parts.append('</body></html>')
    (ROOT/'analysis/rafiq_analysis_report.html').write_text('\n'.join(parts),encoding='utf8')
    print(f'Saved {path}')


def platform_version():
    import platform
    return platform.python_version()


if __name__=='__main__':
    main()
