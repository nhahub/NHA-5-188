"""Check source identity, numerical results, notebook outputs and deck structure."""
from pathlib import Path
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score, roc_auc_score, confusion_matrix

root=Path(__file__).resolve().parents[1]
out=root/'analysis'
df=pd.read_csv(root/'data/stage3/pose_windows_labeled_final.csv')
cfg=json.loads((out/'model_results/model_config.json').read_text())
assert hashlib.sha256((root/'data/stage3/pose_windows_labeled_final.csv').read_bytes()).hexdigest()==cfg['source_csv_sha256']
assert len(cfg['feature_columns'])==83
splits=pd.read_csv(out/'model_results/split_sequences.csv')
assert splits.sequence_id.is_unique and len(splits)==70
p=pd.read_csv(out/'model_results/test_window_predictions.csv')
assert len(p)==145 and p.sequence_id.nunique()==14
keys=['sequence_id','camera_id','person_id','window_id']
ordered=p[keys].merge(df,on=keys,validate='one_to_one')
model=joblib.load(out/'model_results/fall_classifier.joblib')
np.testing.assert_allclose(model.predict_proba(ordered[cfg['feature_columns']])[:,1],p.fall_score,rtol=1e-12,atol=1e-12)
np.testing.assert_array_equal(p.prediction,p.fall_score.ge(cfg['threshold']).astype(int))
actual={'accuracy':accuracy_score(p.fall_target,p.prediction),'precision':precision_score(p.fall_target,p.prediction),
    'recall':recall_score(p.fall_target,p.prediction),'f1':f1_score(p.fall_target,p.prediction),
    'average_precision':average_precision_score(p.fall_target,p.fall_score),'roc_auc':roc_auc_score(p.fall_target,p.fall_score)}
for name,value in actual.items(): assert np.isclose(value,cfg['test_metrics'][name])
np.testing.assert_array_equal(confusion_matrix(p.fall_target,p.prediction),[[130,0],[6,9]])
dictionary=pd.read_csv(out/'tables/feature_dictionary.csv')
assert dictionary.feature.tolist()==cfg['feature_columns']
nb=json.loads((root/'notebooks/judges_data_analysis.ipynb').read_text(encoding='utf8'))
code=[c for c in nb['cells'] if c['cell_type']=='code']
assert len(code)==9 and all(c['execution_count'] is not None for c in code)
assert not any(o['output_type']=='error' for c in code for o in c['outputs'])
assert sum('image/png' in o.get('data',{}) for c in code for o in c['outputs'])==13
for i,c in enumerate(code): compile(c['source'],f'notebook-cell-{i}','exec')
with zipfile.ZipFile(out/'presentation/rafiq_judges_analysis.pptx') as archive:
    names=archive.namelist()
    slides=[n for n in names if n.startswith('ppt/slides/slide') and n.endswith('.xml') and '/' not in n[len('ppt/slides/'):]]
    notes=[n for n in names if n.startswith('ppt/notesSlides/notesSlide') and n.endswith('.xml')]
    assert len(slides)==16 and len(notes)==16
    assert len([n for n in names if n.startswith('ppt/embeddings/') and n.endswith('.xlsx')])==9
    ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
    for part in notes:
        note_text=' '.join(n.text or '' for n in ET.fromstring(archive.read(part)).findall('.//a:t',ns))
        assert 'Notes' in note_text and 'Sources' in note_text
print('PASS: source hash, split IDs, model predictions, confusion counts, metrics, 83 features, 9 executed sections, 13 figures, 16 slides, 16 notes and 9 embedded chart workbooks.')
