from typing import Literal
from pydantic import BaseModel, ConfigDict

class ExperimentConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    model: Literal["logistic", "svm"] = "logistic"

    pca_components: Literal[0, 16, 32] = 0

    C: Literal[0.1, 1.0, 10.0] = 1.0

class ExperimentResult(BaseModel):

    config: ExperimentConfig
    fold_scores: list[float]
    mean_f1: float
    std_f1: float
    mean_train_f1: float
    generalization_gap: float
    execution_time: float