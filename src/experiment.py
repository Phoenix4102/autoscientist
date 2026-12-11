import time
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_validate

from src.schemas import (
    ExperimentConfig,
    ExperimentResult
)


def build_pipeline(config: ExperimentConfig):
    
    if config.model == "logistic":

        model = LogisticRegression(
            alpha=1.0 / config.C,
            max_iter=2000,
            random_state=42
        )
    elif config.model == "svm":

        model = SVC(
            C=config.C,
            kernel="rbf",
            gamma=0.02
        )

    if config.pca_components > 0:
        
        pca = PCA(
            n_components=config.pca_components,
            svd_solver="full"
        )

    else:

        pca = "passthrough"

    pipeline = Pipeline([
        ("scalar", StandardScaler()),
        ("pca", pca),
        ("classifier", model)
    ])

    return pipeline

class ExperimentEngine:

    def __init__(self, X, y, cv_splits):

        if not isinstance(X, np.ndarray):
            raise TypeError(
                f"X must be a NumPy array, received {type(X)}"
            )

        if not isinstance(y, np.ndarray):
            raise TypeError(
                f"y must be a NumPy array, received {type(y)}"
            )

        if y.ndim != 1:
            raise ValueError("y must be a one-dimensional array")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have equal sample counts")

        
        self.X = X
        self.y = y
        self.cv_splits = cv_splits

    def run(
        self,
        config: ExperimentConfig
    ) -> ExperimentResult:

        pipeline = build_pipeline(config)
        
        start_time = time.perf_counter()
        scores = cross_validate(
            estimator=pipeline,
            X=self.X,
            y=self.y,
            cv=self.cv_splits,
            scoring="f1_macro",
            return_train_score=True,
            error_score="raise",
            n_jobs=1
        )

        execution_time = (
            time.perf_counter() - start_time
        )

        validation_scores = scores["test_score"]
        training_scores = scores["train_score"]

        mean_f1 = float(
            np.mean(validation_scores)
        )

        mean_train_f1 = float(
            np.mean(training_scores)
        )

        std_f1 = float(
            np.std(validation_scores, ddof=1)
        )

        generalization_gap = (
            mean_train_f1 - mean_f1
        )

        return ExperimentResult(
            config=config,
            fold_scores=validation_scores.tolist(),
            mean_f1=mean_f1,
            std_f1=std_f1,
            mean_train_f1=mean_train_f1,
            generalization_gap=generalization_gap,
            execution_time=execution_time
        )