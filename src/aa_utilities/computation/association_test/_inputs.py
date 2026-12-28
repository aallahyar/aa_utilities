"""Checks and prepares the data of `pairwise_associations`."""

import numpy as np
import pandas as pd

_NAN_POLICIES = ('raise', 'pairwise')
_DTYPES = ('numeric', 'categorical')


def _infer_dtypes(df, enforce: dict=None):
    """
    Infer numeric and categorical columns by dtype.
    Columns in `enforce` are forced to the specified type regardless of dtype.
    """
    enforce = enforce or {} # default to empty dict if None
    invalid = {col: dtype for col, dtype in enforce.items() if dtype not in _DTYPES}
    if invalid:
        raise ValueError(f'`enforced_dtypes` values must be one of {_DTYPES}, got {invalid}')

    dtypes = pd.Series([''] * len(df.columns), index=df.columns)
    for col in df.columns:
        if col in enforce:
            dtypes.at[col] = enforce[col]
        elif pd.api.types.is_bool_dtype(df[col]):  # checked before numeric, as pandas treats booleans as numeric
            dtypes.at[col] = 'categorical'
        elif pd.api.types.is_numeric_dtype(df[col]):
            dtypes.at[col] = 'numeric'
        else:
            dtypes.at[col] = 'categorical'
    return dtypes


def _as_numbers(column: pd.Series) -> pd.Series:
    """Numbers held as objects, text or categories, and dates or durations (in days), as a numeric column."""
    if column.dtype.kind == 'M':
        column = column - column.min()
    if column.dtype.kind == 'm':  # dividing keeps missing values missing, unlike a cast to integers
        return column / pd.Timedelta(days=1)
    return pd.to_numeric(column.astype(object))


def _join_by_index(df: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Places the columns of `other` next to those of `df`, matching rows by label."""
    for name, frame in (('df', df), ('other', other)):
        if not frame.index.is_unique:
            duplicates = frame.index[frame.index.duplicated()].unique().tolist()
            raise ValueError(f'`{name}` has duplicated index labels: {duplicates[:5]}')

    shared = df.columns.intersection(other.columns).tolist()
    if shared:
        raise ValueError(f'`df` and `other` have overlapping column names: {shared}')

    positions = other.index.get_indexer(df.index)
    if len(df) != len(other) or (positions < 0).any():
        only_df = df.index.difference(other.index).tolist()
        only_other = other.index.difference(df.index).tolist()
        raise ValueError(
            '`df` and `other` must have the same index labels. '
            f'Only in `df`: {only_df[:5]}, only in `other`: {only_other[:5]}'
        )
    return pd.concat([df, other.iloc[positions].set_axis(df.index)], axis=1)


def check_arguments(df: pd.DataFrame, other: pd.DataFrame | None, nan_policy: str) -> None:
    """Refuses what is wrong regardless of the values in the data."""
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(f'`nan_policy` must be one of {_NAN_POLICIES}, got {nan_policy!r}')
    for name, frame in (('df', df), ('other', other)):
        if frame is not None and not frame.columns.is_unique:
            duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
            raise ValueError(f'`{name}` has duplicated column names: {duplicates}')


def prepare_data(
    df: pd.DataFrame,
    other: pd.DataFrame | None,
    enforced_dtypes: dict | None,
    nan_policy: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """One checked frame with the columns of `df` and `other`, and the type of each column."""
    if other is None:
        # creating a local copy to avoid modifying the original
        # dataframe with fillna operations below
        data = df.copy()
    else:
        data = _join_by_index(df, other)

    for col, dtype in (enforced_dtypes or {}).items():
        if dtype == 'numeric' and col in data.columns and not pd.api.types.is_numeric_dtype(data[col]):
            try:
                data[col] = _as_numbers(data[col])
            except (ValueError, TypeError) as error:
                raise ValueError(f'`enforced_dtypes` declares {col!r} numeric, but it is not: {error}') from error

    is_infinite = data.isin([np.inf, -np.inf]).any()
    if is_infinite.any():
        raise ValueError(
            f'Infinite values in columns {is_infinite[is_infinite].index.tolist()}. '
            'Replace them before calling.'
        )
    n_missing = data.isna().sum()
    if nan_policy == 'raise' and n_missing.any():
        raise ValueError(
            f'Missing values per column: {n_missing[n_missing > 0].to_dict()}. '
            "Replace them before calling, or pass `nan_policy='pairwise'`."
        )
    dtypes = _infer_dtypes(data, enforce=enforced_dtypes)

    # convert NaN to a category for categorical variables (if there is any NaN),
    # but keep NaN for numeric variables.
    # `astype(object)` first: a Categorical or nullable column can not take a new 'NaN' level otherwise
    for col in data.columns:
        if dtypes[col] == 'categorical' and data[col].isna().any():
            data[col] = data[col].astype(object).fillna('NaN')

    return data, dtypes
