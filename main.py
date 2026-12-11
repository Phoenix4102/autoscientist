from src.dataset import (
    load_dataset,
    create_cv_splits
)

from src.schemas import ExperimentConfig
from src.experiment import ExperimentEngine

def main():
    X_dev, y_dev, X_test, y_test = load_dataset()

    print("Development data:", X_dev.shape)
    print("Test data:", X_test.shape)

    cv_splits = create_cv_splits(X_dev, y_dev)

    engine = ExperimentEngine(
        X=X_dev,
        y=y_dev,
        cv_splits=cv_splits
    )

    experiments = [

        ExperimentConfig(
            model="logistic",
            pca_components=0,
            C=1.0
        ),

        ExperimentConfig(
            model="logistic",
            pca_components=32,
            C=1.0
        ),

        ExperimentConfig(
            model="svm",
            pca_components=0,
            C=1.0
        ),

        ExperimentConfig(
            model="svm",
            pca_components=32,
            C=1.0
        ),
    ]

    for i, config in enumerate(experiments, start=1):

        print(f"\nExperiment {i}")
        print("-" * 40)

        result = engine.run(config)

        print(result.model_dump_json(indent=2))

if __name__ == "__main__":
    main()