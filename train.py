import json
import pickle
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import Isomap
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from core import FEATURES, ROOT, load_model, neural_input, predict
from my_mlp import MyMLP

SEED = 42


def split(frame, size):
    return train_test_split(frame, train_size=size, random_state=SEED, stratify=frame.fraud)


def main():
    data = pd.read_csv(ROOT / 'data/transactions.csv.gz')
    train, rest = split(data, 0.6)
    valid, test = split(rest, 0.5)
    x = train[FEATURES]
    y = train.fraud
    tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=5,
                                  class_weight='balanced', random_state=SEED)
    boost = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED)
    bag = BaggingClassifier(estimator=clone(tree), n_estimators=15, random_state=SEED)
    stack = StackingClassifier(
        estimators=[('tree', clone(tree)), ('boost', clone(boost).set_params(n_estimators=60))],
        final_estimator=LogisticRegression(class_weight='balanced', max_iter=1000),
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED)
    )
    models = {}
    for key, model in [('ML1', tree), ('ML3', boost), ('ML4', bag), ('ML5', stack)]:
        models[key] = model.fit(x, y)

    subset, _ = split(train, 2000)
    candidates = {}
    scores = {}
    for name, reducer in [('PCA', PCA(2)), ('Isomap', Isomap(n_neighbors=40, n_components=2))]:
        forest = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=SEED)
        candidate = make_pipeline(StandardScaler(), reducer, forest)
        candidate.fit(subset[FEATURES], subset.fraud)
        pred = candidate.predict(valid[FEATURES])
        candidates[name] = candidate
        scores[name] = f1_score(valid.fraud, pred)
    best = max(scores, key=scores.get)
    models['ML2'] = candidates[best]

    scaler = StandardScaler()
    network_train = scaler.fit_transform(neural_input(x))
    network = MyMLP([7, 64, 32, 1], ['relu', 'relu', 'sigmoid'],
                    learning_rate=0.001, optimizer='rmsprop', random_state=SEED)
    network.fit(network_train, y, epochs=25, batch_size=256,
                loss='binary_crossentropy')
    del network.a_values, network.z_values
    models['ML6'] = (scaler, network)
    stats = []
    directory = ROOT / 'models'
    directory.mkdir(exist_ok=True)
    for key in sorted(models):
        with (directory / f'{key}.pkl').open('wb') as stream:
            pickle.dump(models[key], stream, protocol=pickle.HIGHEST_PROTOCOL)
        restored = load_model(key)
        predicted, _ = predict(restored, key, test[FEATURES])
        reference, _ = predict(models[key], key, test[FEATURES])
        np.testing.assert_array_equal(predicted, reference)
        stats.append({'Модель': key, 'F1': f1_score(test.fraud, predicted),
                      'Precision': precision_score(test.fraud, predicted, zero_division=0),
                      'Recall': recall_score(test.fraud, predicted)})
    summary = {'test': stats, 'reducer': best, 'validation': scores}
    (directory / 'metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                             encoding='utf-8')
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == '__main__':
    main()
