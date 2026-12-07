"""Model registry: name -> (pipeline, hyper-parameter grid).

To add a model (e.g. Kirill's NN wrapped in a scikit-learn-style class with fit/predict),
add one entry to `_registry` and it goes through exactly the same evaluation.
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DEFAULT_MODELS = ["dummy", "stump", "logreg", "knn", "svm", "rf", "lgbm", "xgb", "mlp", "torch_mlp"]


def _pipe(clf) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def _registry(seed: int) -> dict:
    reg = {
        # Baselines - every real model must clearly beat these
        "dummy": (_pipe(DummyClassifier(strategy="most_frequent")), {}),
        # depth-1 tree = "best single threshold on one feature" ~ a hand-written rule
        "stump": (_pipe(DecisionTreeClassifier(max_depth=1, random_state=seed)), {}),

        "logreg": (_pipe(LogisticRegression(max_iter=3000, class_weight="balanced")),
                   {"clf__C": [0.1, 1.0, 10.0]}),
        "knn": (_pipe(KNeighborsClassifier()),
                {"clf__n_neighbors": [5, 15], "clf__weights": ["uniform", "distance"]}),
        "svm": (_pipe(SVC(kernel="rbf", class_weight="balanced", random_state=seed)),
                {"clf__C": [1.0, 10.0], "clf__gamma": ["scale", 0.01]}),
        "rf": (_pipe(RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                            n_jobs=1, random_state=seed)),
               {"clf__max_depth": [None, 12], "clf__min_samples_leaf": [1, 5]}),
        "mlp": (_pipe(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                                    early_stopping=True, random_state=seed)),
                {"clf__alpha": [1e-4, 1e-2]}),
    }
    try:
        from lightgbm import LGBMClassifier
        reg["lgbm"] = (_pipe(LGBMClassifier(n_estimators=200, class_weight="balanced", n_jobs=1,
                                            random_state=seed, verbose=-1)),
                       {"clf__num_leaves": [15, 31], "clf__learning_rate": [0.05, 0.1]})
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier
        reg["xgb"] = (_pipe(XGBClassifier(n_estimators=200, tree_method="hist", n_jobs=1,
                                          random_state=seed, verbosity=0)),
                      {"clf__max_depth": [3, 6], "clf__learning_rate": [0.05, 0.1]})
    except ImportError:
        pass
    try:
        from .torch_mlp import PyTorchMLPClassifier
        reg["torch_mlp"] = (
            _pipe(PyTorchMLPClassifier(epochs=40, batch_size=32, random_state=seed)),
            {"clf__hidden_sizes": [(64, 32), (128, 64)], "clf__dropout": [0.2, 0.3], "clf__lr": [1e-3, 3e-4]},
        )
    except ImportError:
        pass
    return reg


def get_models(names: list[str], seed: int) -> dict:
    reg = _registry(seed)
    out = {}
    for n in names:
        if n not in reg:
            print(f"[skip] model '{n}' unavailable (unknown name or library not installed)")
            continue
        out[n] = reg[n]
    return out
