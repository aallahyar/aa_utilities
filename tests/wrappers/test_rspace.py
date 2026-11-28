# tests/wrappers/test_rspace.py

import os

import pytest
import numpy as np
import pandas as pd

try:
    from aa_utilities.wrappers import RSpace, RWarning, RMessage, RError  # noqa: F401  (availability probe; the `rspace` fixture is in conftest.py)

    RSPACE_AVAILABLE = True
except (ImportError, OSError):  # a broken import of our own code must fail, not skip
    if os.environ.get('CI'):
        raise  # R and rpy2 are installed on CI, so a missing RSpace there must not silently skip these tests
    RSPACE_AVAILABLE = False

requires_rspace = pytest.mark.skipif(
    not RSPACE_AVAILABLE,
    reason='RSpace or its runtime dependencies are not available',
)

# ----- Initializations -----


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(seed=42)
    return pd.DataFrame(
        {
            'id': np.arange(1, 6, dtype=int),
            'grp': ['A', 'B', 'A', 'B', 'A'],
            'x': rng.integers(0, 100, size=5),
            'y': rng.normal(0.0, 1.0, size=5),
        }
    )


# ----- Scalars -----


@requires_rspace
def test_int_roundtrip(rspace):
    rspace['var_int'] = 3
    assert isinstance(rspace['var_int'], (int, np.integer))
    assert int(rspace['var_int']) == 3


@requires_rspace
def test_float_roundtrip(rspace):
    rspace['var_flt'] = 2.0
    out = rspace['var_flt']
    assert isinstance(out, (float, np.floating))
    assert out == pytest.approx(2.0)


@requires_rspace
def test_string_roundtrip(rspace):
    rspace['var_str'] = 'Hello, RSpace!'
    out = rspace['var_str']
    assert isinstance(out, str)
    assert out == 'Hello, RSpace!'


@requires_rspace
@pytest.mark.parametrize('value', [True, False])
def test_bool_roundtrip(rspace, value):
    rspace['var_bool'] = value
    out = rspace['var_bool']
    assert isinstance(out, bool)
    assert out is value


@requires_rspace
def test_logical_na_scalar_is_pd_na(rspace):
    rspace('x <- NA')
    assert rspace['x'] is pd.NA


@requires_rspace
def test_complex_scalar_from_r(rspace):
    rspace('x <- 1+2i')
    out = rspace['x']
    assert isinstance(out, complex)
    assert out == 1 + 2j


@requires_rspace
def test_integer_na_scalar_is_pd_na(rspace):
    rspace('x <- NA_integer_')
    assert rspace['x'] is pd.NA


# ----- Missing values in integer / logical vectors -----


@requires_rspace
@pytest.mark.parametrize(
    'r_code, dtype, expected',
    [
        ('c(1L, NA, 3L)', 'Int64', [1, None, 3]),
        ('c(TRUE, NA, FALSE)', 'boolean', [True, None, False]),
    ],
)
def test_na_in_integer_and_logical_vectors_uses_nullable_dtypes(rspace, r_code, dtype, expected):
    rspace(f'x <- {r_code}')
    out = rspace['x']
    assert str(out.dtype) == dtype
    assert [None if pd.isna(v) else v for v in out] == expected


@requires_rspace
def test_na_in_named_integer_vector_keeps_names(rspace):
    rspace('x <- c(a = 1L, b = NA, c = 3L)')
    out = rspace['x']
    assert list(out.index) == ['a', 'b', 'c']
    assert out.isna().tolist() == [False, True, False]


@requires_rspace
def test_vectors_without_na_keep_plain_dtypes(rspace):
    rspace('i <- c(1L, 2L); l <- c(TRUE, FALSE)')
    assert rspace['i'].dtype == np.int64
    assert rspace['l'].dtype == bool


@requires_rspace
def test_na_in_dataframe_integer_and_logical_columns(rspace):
    rspace('df <- data.frame(i = c(1L, NA, 3L), l = c(TRUE, NA, FALSE), d = c(1.5, NA, 3), f = factor(c("a", NA, "b")))')
    out = rspace['df']
    assert str(out['i'].dtype) == 'Int64'
    assert str(out['l'].dtype) == 'boolean'
    for column in ['i', 'l', 'd', 'f']:
        assert out[column].isna().tolist() == [False, True, False], column
    assert out['i'].dropna().tolist() == [1, 3]


# ----- Sequence types -----


@requires_rspace
def test_list_roundtrip(rspace):
    py_list = ['Hello, RSpace!', 'This is a test.', 'asdfasd']
    rspace['lst'] = py_list
    out_list = rspace['lst']
    # Expect list;
    assert isinstance(out_list, (list, pd.Series))
    assert list(out_list) == py_list


@requires_rspace
def test_dict_roundtrip(rspace):
    py_dict = {'key1': 'val1', 'key2': 'val2', 'key3': 'val3'}
    rspace['dct'] = py_dict
    out_dict = rspace['dct']

    # Prefer exact dict round-trip
    if isinstance(out_dict, dict):
        assert out_dict == py_dict
    elif isinstance(out_dict, pd.Series):
        assert out_dict.to_dict() == py_dict
    # Fall back: explicitly fail on unexpected types
    else:
        pytest.fail(f'Unexpected dict round-trip type: {type(out_dict)}')


# ----- Numpy arrays -----


@requires_rspace
def test_vector_roundtrip(rspace):
    vec = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    rspace['vec'] = vec
    out_vec = rspace['vec']

    # Accept array-like; coerce for comparison
    out_vec_np = np.array(out_vec, dtype=float).reshape(-1)
    assert out_vec_np.shape == vec.shape
    assert np.allclose(out_vec_np, vec)


@requires_rspace
def test_matrix_roundtrip(rspace):
    mat = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
    rspace['arr_2d'] = mat
    out_mat = rspace['arr_2d']

    out_mat_np = np.array(out_mat, dtype=float)
    assert out_mat_np.shape == mat.shape
    assert np.allclose(out_mat_np, mat)


@requires_rspace
@pytest.mark.parametrize(
    'r_code, expected',
    [
        ('matrix(1:6, 2)', [[1, 3, 5], [2, 4, 6]]),
        ('matrix(c(TRUE, FALSE, TRUE, TRUE, FALSE, FALSE), 2)', [[True, True, False], [False, True, False]]),
        ('matrix(c(1.5, 2, 3, 4, 5, 6), 2)', [[1.5, 3.0, 5.0], [2.0, 4.0, 6.0]]),
        ('matrix(c("a", "b", "c", "d", "e", "f"), 2)', [['a', 'c', 'e'], ['b', 'd', 'f']]),
        ('matrix(c(1+1i, 2, 3, 4, 5, 6), 2)', [[1 + 1j, 3, 5], [2, 4, 6]]),
    ],
    ids=['integer', 'logical', 'double', 'character', 'complex'],
)
def test_matrix_keeps_shape_and_values_for_every_type(rspace, r_code, expected):
    rspace(f'm <- {r_code}')
    out = rspace['m']
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (2, 3)
    assert out.to_numpy().tolist() == expected


@requires_rspace
def test_matrix_dimnames_apply_to_logical_matrix(rspace):
    rspace('m <- matrix(c(TRUE, FALSE, TRUE, TRUE), 2, dimnames = list(c("r1", "r2"), c("c1", "c2")))')
    out = rspace['m']
    assert list(out.index) == ['r1', 'r2']
    assert list(out.columns) == ['c1', 'c2']
    assert not out.loc['r2', 'c1']


@requires_rspace
@pytest.mark.parametrize(
    'r_code, dtype',
    [
        ('matrix(c(1L, NA, 3L, 4L), 2)', 'Int64'),
        ('matrix(c(TRUE, NA, FALSE, TRUE), 2)', 'boolean'),
    ],
    ids=['integer', 'logical'],
)
def test_na_in_integer_and_logical_matrices(rspace, r_code, dtype):
    rspace(f'm <- {r_code}')
    out = rspace['m']
    assert out.shape == (2, 2)
    assert {str(d) for d in out.dtypes} == {dtype}
    assert out.isna().to_numpy().tolist() == [[False, False], [True, False]]
    assert out.iloc[1, 0] is pd.NA


@requires_rspace
def test_one_by_one_matrix_stays_a_matrix(rspace):
    rspace('m <- matrix(5L, 1, 1)')
    out = rspace['m']
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (1, 1)
    assert out.iloc[0, 0] == 5


@requires_rspace
def test_empty_matrix_keeps_columns(rspace):
    rspace('m <- matrix(numeric(0), 0, 2)')
    assert rspace['m'].shape == (0, 2)


@requires_rspace
def test_logical_array_with_more_than_two_dimensions(rspace):
    rspace('a <- array(c(TRUE, FALSE), c(2, 2, 2))')
    out = rspace['a']
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 2, 2)
    assert out[:, 0, 0].tolist() == [True, False]  # R fills the first dimension fastest
    assert out[0, 1, 0] == True  # noqa: E712


@requires_rspace
def test_table_conversions(rspace):
    rspace('t2 <- table(c("a", "b", "a"), c("x", "y", "x")); t1 <- table(c("a", "b", "a"))')
    two_dim, one_dim = rspace['t2'], rspace['t1']
    assert two_dim.to_numpy().tolist() == [[2, 0], [0, 1]]
    assert one_dim.to_dict() == {'a': 2, 'b': 1}


@requires_rspace
def test_numpy_boolean_and_integer_matrices_roundtrip(rspace):
    for original in (np.array([[True, False], [False, True]]), np.array([[1, 2], [3, 4]])):
        rspace['mat'] = original
        out = rspace['mat']
        assert out.shape == original.shape
        assert out.to_numpy().tolist() == original.tolist()


# ----- Pandas DataFrame -----


@requires_rspace
def test_dataframe_roundtrip(rspace, sample_df):
    rspace['df'] = sample_df
    out_df = rspace['df']

    # Coerce to pandas if needed
    if not isinstance(out_df, pd.DataFrame):
        out_df = pd.DataFrame(out_df)

    # Shape and columns set must match (order can differ)
    assert out_df.shape == sample_df.shape
    assert list(out_df.columns) == list(sample_df.columns)

    # Value checks with dtype tolerance
    for col in sample_df.columns:
        if pd.api.types.is_numeric_dtype(sample_df[col]):
            left = pd.to_numeric(out_df[col], errors='coerce').to_numpy(dtype=float)
            right = sample_df[col].to_numpy(dtype=float)
            assert np.allclose(left, right, equal_nan=True, atol=1e-8, rtol=1e-8)
        else:
            assert list(out_df[col].astype(str)) == list(sample_df[col].astype(str))


# ----- __call__ behavior -----


@requires_rspace
def test_call_scalar_conversion(rspace):
    out = rspace('1 + 2')
    assert isinstance(out, (int, float, np.integer, np.floating))
    assert float(out) == pytest.approx(3.0)


@requires_rspace
def test_call_null_conversion(rspace):
    out = rspace('NULL')
    assert out is None


@requires_rspace
def test_call_without_conversion_returns_r_object(rspace):
    out = rspace('1 + 2', convert=False)
    assert not isinstance(out, (int, float, np.integer, np.floating))


@requires_rspace
def test_getitem_missing_key_raises_keyerror(rspace):
    with pytest.raises(KeyError):
        _ = rspace['__definitely_missing_object__']


# ----- Helpers for nested-structure tests -----


def _assert_df_values_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Value-level equality check with dtype tolerance (mirrors test_dataframe_roundtrip logic)."""
    assert actual.shape == expected.shape
    assert list(actual.columns) == list(expected.columns)
    for col in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[col]):
            left = pd.to_numeric(actual[col], errors='coerce').to_numpy(dtype=float)
            right = expected[col].to_numpy(dtype=float)
            assert np.allclose(left, right, equal_nan=True, atol=1e-8, rtol=1e-8)
        else:
            assert list(actual[col].astype(str)) == list(expected[col].astype(str))


@pytest.fixture
def two_dataframes():
    """Two simple numeric DataFrames for nested-structure tests."""
    rng = np.random.default_rng(seed=0)
    df1 = pd.DataFrame({'a': rng.integers(0, 10, 4).astype(float), 'b': rng.normal(size=4)})
    df2 = pd.DataFrame({'x': rng.integers(0, 10, 3).astype(float), 'y': rng.normal(size=3)})
    return df1, df2


# ----- R → Python: generic list types -----


@requires_rspace
def test_named_list_of_dataframes_from_r(rspace):
    rspace('''
    df1 <- data.frame(a = c(1.0, 2.0, 3.0), b = c(4.0, 5.0, 6.0))
    df2 <- data.frame(x = c(7.0, 8.0), y = c(9.0, 10.0))
    lst <- list(first = df1, second = df2)
    ''')
    out = rspace['lst']
    assert isinstance(out, dict)
    assert set(out.keys()) == {'first', 'second'}
    assert isinstance(out['first'], pd.DataFrame)
    assert isinstance(out['second'], pd.DataFrame)
    assert list(out['first'].columns) == ['a', 'b']
    assert list(out['second'].columns) == ['x', 'y']


@requires_rspace
def test_unnamed_list_of_dataframes_from_r(rspace):
    rspace('''
    df1 <- data.frame(a = c(1.0, 2.0))
    df2 <- data.frame(b = c(3.0, 4.0))
    lst <- list(df1, df2)
    ''')
    out = rspace['lst']
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(isinstance(el, pd.DataFrame) for el in out)


@requires_rspace
def test_nested_named_list_from_r(rspace):
    rspace('''
    df <- data.frame(v = c(1.0, 2.0, 3.0))
    nested <- list(outer = list(inner = df))
    ''')
    out = rspace['nested']
    assert isinstance(out, dict)
    assert isinstance(out['outer'], dict)
    assert isinstance(out['outer']['inner'], pd.DataFrame)
    assert list(out['outer']['inner'].columns) == ['v']


@requires_rspace
def test_mixed_type_named_list_from_r(rspace):
    rspace("mixed <- list(a = 42L, b = 'hello', c = c(1.0, 2.0, 3.0))")
    out = rspace['mixed']
    assert isinstance(out, dict)
    assert set(out.keys()) == {'a', 'b', 'c'}
    assert int(out['a']) == 42
    assert str(out['b']) == 'hello'
    assert isinstance(out['c'], pd.Series)
    assert np.allclose(out['c'].to_numpy(dtype=float), [1.0, 2.0, 3.0])


@requires_rspace
def test_null_inside_named_list_from_r(rspace):
    rspace("lst_null <- list(a = NULL, b = 42L)")
    out = rspace['lst_null']
    assert isinstance(out, dict)
    assert out['a'] is None
    assert int(out['b']) == 42


@requires_rspace
def test_length1_named_list_is_dict_not_scalar(rspace):
    """A named list of length 1 must return a dict, not be coerced to a scalar."""
    rspace("single <- list(a = 42L)")
    out = rspace['single']
    assert isinstance(out, dict)
    assert int(out['a']) == 42


@requires_rspace
def test_dataframe_metadata_preserved_inside_list(rspace):
    """Column names and row names of a DataFrame must survive extraction from a named list."""
    rspace('''
    df <- data.frame(col_a = c(1.0, 2.0, 3.0), col_b = c(4.0, 5.0, 6.0))
    rownames(df) <- c('r1', 'r2', 'r3')
    wrapped <- list(data = df)
    ''')
    out = rspace['wrapped']
    df_out = out['data']
    assert isinstance(df_out, pd.DataFrame)
    assert list(df_out.columns) == ['col_a', 'col_b']
    assert list(df_out.index) == ['r1', 'r2', 'r3']


@requires_rspace
def test_duplicate_names_raises_valueerror(rspace):
    rspace("dupes <- list(a = 1, a = 2)")
    with pytest.raises(ValueError, match='duplicate'):
        _ = rspace['dupes']


# ----- Python → R → Python: round-trips for nested types -----


@requires_rspace
def test_dict_of_dataframes_roundtrip(rspace, two_dataframes):
    df1, df2 = two_dataframes
    rspace['dfs'] = {'first': df1, 'second': df2}
    out = rspace['dfs']
    assert isinstance(out, dict)
    assert set(out.keys()) == {'first', 'second'}
    _assert_df_values_equal(out['first'], df1)
    _assert_df_values_equal(out['second'], df2)


@requires_rspace
def test_nested_dict_roundtrip(rspace, two_dataframes):
    df1, _ = two_dataframes
    rspace['nested'] = {'outer': {'inner': df1}}
    out = rspace['nested']
    assert isinstance(out, dict)
    assert isinstance(out['outer'], dict)
    _assert_df_values_equal(out['outer']['inner'], df1)


@requires_rspace
def test_list_of_dataframes_roundtrip(rspace, two_dataframes):
    df1, df2 = two_dataframes
    rspace['lst'] = [df1, df2]
    out = rspace['lst']
    assert isinstance(out, list)
    assert len(out) == 2
    _assert_df_values_equal(out[0], df1)
    _assert_df_values_equal(out[1], df2)


# ----- Warnings / messages / errors -----


@requires_rspace
def test_multiline_warning_is_a_single_entry(rspace):
    rspace('warning("first line\nsecond line\nthird line")')
    assert len(rspace.warnings) == 1
    assert rspace.warnings[0].message == 'first line\nsecond line\nthird line'


@requires_rspace
def test_repeated_identical_warnings_are_each_recorded(rspace):
    rspace('warning("same message"); warning("same message")')
    assert len(rspace.warnings) == 2
    assert [w.message for w in rspace.warnings] == ['same message', 'same message']


@requires_rspace
def test_warning_call_reflects_the_raising_function(rspace):
    rspace('f <- function(x) { warning("oops"); x }; f(10)')
    assert rspace.warnings[-1].call == 'f(10)'
    assert 'warning' in rspace.warnings[-1].classes


@requires_rspace
def test_suppress_warnings_is_respected(rspace):
    rspace.clear_warnings()
    rspace('suppressWarnings(warning("should not be recorded"))')
    assert rspace.warnings == []


@requires_rspace
def test_message_is_captured_separately_from_warnings(rspace):
    rspace.clear_warnings()
    rspace.clear_messages()
    rspace('message("hello\nsecond line")')
    assert rspace.warnings == []
    assert len(rspace.messages) == 1
    assert rspace.messages[0].message == 'hello\nsecond line'  # trailing message() newline is stripped


@requires_rspace
def test_warnings_before_an_error_are_still_recorded(rspace):
    rspace.clear_warnings()
    with pytest.raises(RError):
        rspace('warning("before the error"); stop("boom")')
    assert len(rspace.warnings) == 1
    assert rspace.warnings[0].message == 'before the error'


@requires_rspace
def test_error_raises_rerror_with_structured_fields(rspace):
    with pytest.raises(RError) as excinfo:
        rspace('stop("custom failure message")')
    error = excinfo.value
    assert isinstance(error, RuntimeError)
    assert error.message == 'custom failure message'
    assert 'error' in error.classes


@requires_rspace
def test_error_message_is_not_truncated(rspace):
    long_message = 'x' * 2000
    with pytest.raises(RError) as excinfo:
        rspace(f'stop("{long_message}")')
    assert excinfo.value.message == long_message


@requires_rspace
def test_capture_warnings_still_slices_correctly(rspace):
    rspace.clear_warnings()
    rspace('warning("outside the block")')
    with rspace.capture_warnings() as warnings:
        rspace('warning("inside the block 1")')
        rspace('warning("inside the block 2")')
    assert [w.message for w in warnings] == ['inside the block 1', 'inside the block 2']


@requires_rspace
def test_wrapper_does_not_alter_the_computed_value(rspace):
    from rpy2 import robjects as ro

    code = 'set.seed(123); x <- rnorm(200); y <- 2 * x + rnorm(200, sd = 0.5); unname(coef(lm(y ~ x)))'
    direct = np.array(list(ro.r(code)))
    via_rspace = np.array(rspace(code))
    assert np.array_equal(direct, via_rspace)


@requires_rspace
def test_invisible_assignment_still_returns_none(rspace):
    # matches plain `ro.r()`'s own `invisible=True` default, see `_RUNNER_SOURCE`
    assert rspace('some_var <- 1') is None
    assert rspace('invisible(42)') is None
    assert rspace('42') == pytest.approx(42.0)


@requires_rspace
def test_zero_column_matrix_keeps_its_rows(rspace):
    rspace('m <- matrix(numeric(0), 3, 0)')
    assert rspace['m'].shape == (3, 0)
    rspace('m2 <- matrix(numeric(0), 3, 0, dimnames = list(c("a", "b", "c"), NULL))')
    assert rspace['m2'].index.tolist() == ['a', 'b', 'c']


@requires_rspace
def test_non_atomic_r_objects_are_not_turned_into_series(rspace):
    out = rspace('function(x) x')
    assert not isinstance(out, pd.Series)
    assert callable(out)


@requires_rspace
def test_clear_warnings_inside_a_capture_does_not_lose_later_warnings(rspace):
    rspace('warning("before")')
    with rspace.capture_warnings() as warnings:
        rspace.clear_warnings()
        rspace('warning("after")')
    assert [w.message for w in warnings] == ['after']


@requires_rspace
def test_clear_messages_inside_a_capture_does_not_lose_later_messages(rspace):
    rspace('message("before")')
    with rspace.capture_messages() as messages:
        rspace.clear_messages()
        rspace('message("after")')
    assert [m.message for m in messages] == ['after']


@requires_rspace
def test_nested_captures_each_receive_the_warnings(rspace):
    with rspace.capture_warnings() as outer:
        rspace('warning("one")')
        with rspace.capture_warnings() as inner:
            rspace('warning("two")')
    assert [w.message for w in outer] == ['one', 'two']
    assert [w.message for w in inner] == ['two']


@requires_rspace
def test_warnings_become_errors_when_r_is_set_to_do_so(rspace):
    rspace('options(warn = 2)')
    try:
        with pytest.raises(RError, match='converted from warning'):
            rspace('as.integer("x")')
    finally:
        rspace('options(warn = 0)')


@requires_rspace
def test_close_without_a_running_ipython_shell_does_not_fail():
    rspace = RSpace(ipython=True)
    rspace.close()


# ----- child spaces: a private R environment per space -----


def test_child_space_keeps_its_variables_to_itself(rspace):
    child, sibling = rspace.child(), rspace.child()
    child['child_only_value'] = 5
    assert child['child_only_value'] == 5
    for other in (rspace, sibling):
        with pytest.raises(KeyError):
            other['child_only_value']

    child('same_name_in_two_spaces <- 1')
    sibling('same_name_in_two_spaces <- 2')
    assert (child['same_name_in_two_spaces'], sibling['same_name_in_two_spaces']) == (1, 2)


def test_child_space_still_sees_the_global_environment(rspace):
    rspace['global_value_for_child'] = 7
    assert rspace.child()('global_value_for_child * 2') == 14


def test_child_space_has_its_own_warnings_and_messages(rspace):
    child = rspace.child()
    child('warning("only the child")', convert=False)
    child('message("only the child")', convert=False)
    assert [warning.message for warning in child.warnings] == ['only the child']
    assert [message.message for message in child.messages] == ['only the child']
    assert rspace.warnings == [] and rspace.messages == []


def test_child_space_errors_and_visibility_behave_like_the_global_space(rspace):
    child = rspace.child()
    assert child('invisible_assignment <- 1') is None
    with pytest.raises(RError):
        child('stop("boom")')
