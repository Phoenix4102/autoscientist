from sklearn.datasets import load_digits

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)

def load_dataset(seed=42):
    X, y = load_digits(return_X_y=True)

    # Isolate the final test set
    X_pool, X_test, y_pool, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=seed
    )

    # Simulate a limited-data environment.
    X_dev, _, y_dev, _ = train_test_split(
        X_pool,
        y_pool,
        train_size=400,
        stratify=y_pool,
        random_state=seed
    )

    return X_dev, y_dev, X_test, y_test

def create_cv_splits(X, y, seed=42):
    
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=seed
    )

    return list(cv.split(X, y))