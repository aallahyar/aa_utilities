import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def covariates():
    rng = np.random.default_rng(seed=42)
    sample_ids = [f's{i}' for i in range(40)]
    return pd.DataFrame(
        {
            'age': rng.normal(size=40),
            'sex': rng.choice(['f', 'm'], size=40),
            'site': rng.choice(['x', 'y', 'z'], size=40),
        },
        index=sample_ids,
    )


@pytest.fixture
def components(covariates):
    rng = np.random.default_rng(seed=1)
    return pd.DataFrame(
        rng.normal(size=(40, 2)), columns=['PC1', 'PC2'], index=covariates.index
    )
