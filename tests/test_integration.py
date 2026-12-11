"""Recorrido de datos preparados -> representación -> selección y bloqueo de test."""
import json

import joblib
import pandas as pd
import pytest

from cordis.common import config, read_json, write_json
from cordis.part2_classical import train_classical
from cordis.reporting import freeze_evaluation_plan
from cordis.representations import build_lexical, feature_path, load_features
from cordis.text import tokens


@pytest.fixture
def experiment(tmp_path):
    cfg = config()
    for key in ['data_dir', 'processed_dir', 'artifacts_dir', 'results_dir']:
        cfg[key] = tmp_path / key
        cfg[key].mkdir()
    cfg['tfidf'].update(min_df=1, max_df=1.0, max_features=100, ngram_range=[1, 1])
    cfg['classical'] = {'C': [0.1], 'class_weight': [None]}
    rows = []
    for c, words in [('43', 'laser photon optics'), ('39', 'patient medical clinical')]:
        for i in range(15):
            split = 'train' if i < 9 else 'validation' if i < 12 else 'test'
            rows.append({'projectID': f'{c}{i:02d}', 'summary': words + (' secretunseenword' if split == 'test' else ''),
                         'label_l2': c, 'label_l1': '23' if c == '43' else '21',
                         'split': split, 'text_group': f'{c}_{i}'})
    df = pd.DataFrame(rows).sort_values('projectID').reset_index(drop=True)
    df.to_json(cfg['processed_dir'] / 'projects.jsonl', orient='records', lines=True)
    return cfg, df


def test_real_feature_builder_excludes_test_vocabulary_and_classifier_selects_validation(experiment):
    cfg, df = experiment
    build_lexical(cfg, ['tfidf'])
    vectorizer = joblib.load(feature_path(cfg, 'tfidf') / 'vectorizer.joblib')
    assert tokens('secretunseenword')[0] not in vectorizer.vocabulary_
    matrix, info = load_features(cfg, 'tfidf', df)
    assert matrix.shape[0] == len(df)
    assert info['fit_split'] == 'train'
    train_classical(cfg, 'tfidf', 2)
    manifest = read_json(cfg['artifacts_dir'] / 'runs/l2_svm_tfidf/manifest.json')
    assert manifest['selected_on'] == 'validation_macro_f1'
    assert manifest['validation']['macro_f1'] == 1.0
    assert not (cfg['results_dir'] / 'evaluation_plan.json').exists()


def test_changed_candidate_after_opening_test_is_rejected(experiment):
    cfg, _ = experiment
    paths = []
    for level in [1, 2]:
        p = cfg['artifacts_dir'] / f'runs/l{level}_toy/manifest.json'
        write_json(p, {'name': f'l{level}_toy', 'kind': 'classical', 'level': level,
                       'validation': {'macro_f1': 0.5}})
        paths.append(p)
    first = freeze_evaluation_plan(cfg, paths)
    assert freeze_evaluation_plan(cfg, paths) == first
    changed = read_json(paths[0])
    changed['validation']['macro_f1'] = 0.6
    write_json(paths[0], changed)
    with pytest.raises(ValueError, match='ya se abrió'):
        freeze_evaluation_plan(cfg, paths)
