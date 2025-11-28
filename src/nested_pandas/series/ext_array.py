# This code is massively adopted from pandas' ArrowExtensionArray. Pandas license is required for this code:
#
# BSD 3-Clause License
#
# Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team
# All rights reserved.
#
# Copyright (c) 2011-2024, Open source contributors.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# typing.Self and "|" union syntax don't exist in Python 3.9
from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Sequence
from typing import Any, Callable, cast

import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import ArrayLike
from pandas import Index
from pandas._typing import InterpolateOptions, Self
from pandas.api.extensions import no_default
from pandas.core.arrays import ArrowExtensionArray, ExtensionArray
from pandas.core.dtypes.common import is_float_dtype
from pandas.core.indexers import check_array_indexer, unpack_tuple_and_ellipses, validate_indices
from pandas.io.formats.format import format_array

from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.utils import (
    enumerate_chunks,
    is_pa_type_a_list,
    transpose_list_struct_array,
    transpose_struct_list_array,
    transpose_struct_list_type,
    validate_struct_list_array_for_equal_lengths,
)

__all__ = ["NestedExtensionArray"]


BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK = True
"""Use a trick to by-pass pandas limitations on extension array formatting

Pandas array formatting works in a way, that Pandas objects are always
being formatted with `str()`, see _GenericArrayFormatter._format_strings()
method:
https://github.com/pandas-dev/pandas/blob/0d85d57b18b18e6b216ff081eac0952cb27d0e13/pandas/io/formats/format.py#L1219

_GenericArrayFormatter is used after _ExtensionArrayFormatter was called
initially and extracted values from the extension array with
np.asarray(values, dtype=object):
https://github.com/pandas-dev/pandas/blob/0d85d57b18b18e6b216ff081eac0952cb27d0e13/pandas/io/formats/format.py#L1516

Since our implementation of numpy conversion would return an object array
of data-frames, these data-frames would always be converted using `str()`,
which produces ugly and unreadable output. That's why when `__array__` is
called we check if it was actually called by _ExtensionArrayFormatter and
instead of returning a numpy array of data-frames, we return an array of
`_DataFrameWrapperForRepresentation` objects. That class is used for that
purposes only and should never be used for anything else.
"""
try:
    from pandas.io.formats.format import _ExtensionArrayFormatter
except ImportError:
    BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK = False

NESTED_EXTENSION_ARRAY_FORMATTING_MAX_ITEMS_TO_SHOW = 1
"""Maximum number of nested data-frame's rows to show inside a parent object"""


def _is_called_from_func(func: Callable) -> bool:
    """Check if the given function appears in the call stack by matching its code object.

    Parameters
    ----------
    func
        Function to check

    Returns
    -------
    bool
    """
    from inspect import currentframe

    frame = currentframe()
    while frame:
        if frame.f_code is func.__code__:
            return True
        frame = frame.f_back  # Move up the call stack
    return False


def _is_called_from_ext_array_fmter_fmt_strings():
    """Check if the code was called from _ExtensionArrayFormatter._format_strings

    Returns
    -------
    bool
    """
    if not BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK:
        raise RuntimeError("Set BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK to True")
    return _is_called_from_func(_ExtensionArrayFormatter._format_strings)


class _DataFrameWrapperForRepresentation:
    """A class used to store nested data-frames for the formatting purposes

    It encapsulates the input data-frame and gives access to all its attributes

    Parameters
    ----------
    df : pd.DataFrame
        Data

    Notes
    -----
    Do not use it out of the formatting code
    """

    def __init__(self, df):
        self.__internal_nested_df = df

    def __getattr__(self, item):
        return getattr(self.__internal_nested_df, item)

    def __len__(self):
        return len(self.__internal_nested_df)


def to_pyarrow_dtype(dtype: NestedDtype | pd.ArrowDtype | pa.DataType | None) -> pa.DataType | None:
    """Convert the dtype to pyarrow.DataType"""
    if isinstance(dtype, NestedDtype):
        return dtype.pyarrow_dtype
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.pyarrow_dtype
    if isinstance(dtype, pa.DataType):
        return dtype
    return None


def replace_with_mask(array: pa.ChunkedArray, mask: pa.BooleanArray, value: pa.Array) -> pa.ChunkedArray:
    """Replace the elements of the array with the value where the mask is True"""
    # TODO: performance optimization
    # https://github.com/lincc-frameworks/nested-pandas/issues/52

    # If mask is [False, True, False, True], mask_cumsum will be [0, 1, 1, 2]
    # So we put value items to the right positions in broadcast_value, while duplicate some other items for
    # the positions where mask is False.
    mask_cumsum = pa.compute.cumulative_sum(mask.cast(pa.int32()))
    value_index = pa.compute.subtract(mask_cumsum, 1)
    value_index = pa.compute.if_else(pa.compute.less(value_index, 0), 0, value_index)

    broadcast_value = value.take(value_index)
    return pa.compute.if_else(mask, broadcast_value, array)


def convert_df_to_pa_scalar(df: pd.DataFrame, *, pa_type: pa.DataType | None) -> pa.Scalar:
    d = {column: series.values for column, series in df.to_dict("series").items()}
    return pa.scalar(d, type=pa_type, from_pandas=True)


class NestedExtensionArray(ExtensionArray):
    """Pandas extension array for nested dataframes

    Parameters
    ----------
    values : pyarrow.Array or pyarrow.ChunkedArray
        The array to be wrapped, must be a struct array with all fields being list
        arrays of the same lengths.

    validate : bool, default True
        Whether to validate the input array.

    Raises
    ------
    ValueError
        If the input array is not a struct array or if any of the fields is not
        a list array or if the list arrays have different lengths.
    """

    _chunked_array: pa.ChunkedArray
    _dtype: NestedDtype

    def __init__(self, values: (pa.Array | pa.ChunkedArray), *, validate: bool = True) -> None:
        if isinstance(values, pa.Array):
            self._chunked_array = pa.chunked_array([values])
        else:
            self._chunked_array = values

        if validate:
            self._validate(self._chunked_array)

        self._dtype = NestedDtype(self._chunked_array.type)

    @property
    def dtype(self) -> NestedDtype:
        """ExtensionArray dtype"""
        return self._dtype

    @property
    def nbytes(self) -> int:
        """Number of bytes consumed by the data in memory."""
        return self._chunked_array.nbytes

    def __len__(self) -> int:
        return len(self._chunked_array)

    def __arrow_array__(self, type=None):
        """Convert the extension array to a PyArrow array."""
        return self._chunked_array

    def __array__(self, dtype=None):
        """Convert the extension array to a numpy array."""
        if BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK and _is_called_from_ext_array_fmter_fmt_strings():
            return np.array([_DataFrameWrapperForRepresentation(df) for df in self], dtype=object)
        return np.array([df for df in self], dtype=object)

    def __getitem__(self, item):
        if isinstance(item, int):
            scalar = self._chunked_array[item]
            if scalar is None:
                return None
            return self._convert_struct_scalar_to_df(scalar, copy=False)
        
        if isinstance(item, slice):
            return NestedExtensionArray(self._chunked_array[item], validate=False)
        
        item = check_array_indexer(self, item)
        if isinstance(item, np.ndarray) and item.dtype == bool:
            return NestedExtensionArray(self._chunked_array.filter(pa.array(item)), validate=False)
        
        return NestedExtensionArray(self._chunked_array.take(item), validate=False)

    def copy(self) -> Self:
        """Return a copy of the extension array."""
        return NestedExtensionArray(self._chunked_array, validate=False)

    def isna(self) -> np.ndarray:
        """Boolean NumPy array indicating if each value is missing."""
        return np.array(self._chunked_array.is_null().to_numpy())

    @property
    def _hasna(self) -> bool:
        return self._chunked_array.null_count > 0

    def take(self, indices, *, allow_fill: bool = False, fill_value: Any = None) -> Self:
        """
        Take elements from an array.
        """
        if allow_fill:
            indices = np.asarray(indices)
            validate_indices(indices, len(self))

            if fill_value is None:
                fill_value = self.dtype.na_value

            if (indices < -1).any():
                raise ValueError("Invalid value in 'indices'.")

            mask = indices == -1
            if mask.any():
                indices[mask] = 0

        result = self._chunked_array.take(indices)
        if allow_fill and mask.any():
            if not isinstance(fill_value, pa.Scalar):
                fill_value = self._box_pa_scalar(fill_value, pa_type=self._pyarrow_dtype)
            result = replace_with_mask(result, pa.array(mask), pa.array([fill_value] * len(result)))

        return NestedExtensionArray(result, validate=False)

    @property
    def _pyarrow_dtype(self) -> pa.StructType:
        """PyArrow data type of the extension array"""
        return self._chunked_array.type

    @property
    def _pyarrow_list_struct_dtype(self) -> pa.ListType:
        """PyArrow data type of the list-struct view over the ext. array"""
        return pa.list_(transpose_struct_list_type(self._pyarrow_dtype))

    @property
    def chunked_array(self) -> pa.ChunkedArray:
        """The underlying PyArrow ChunkedArray"""
        return self._chunked_array

    @property
    def chunked_list_struct_array(self) -> pa.ChunkedArray:
        """Chunked list-struct view over the extension array"""
        return transpose_struct_list_array(self._chunked_array)

    @staticmethod
    def _validate(array: pa.ChunkedArray) -> None:
        """Validate the input array."""
        if not isinstance(array.type, pa.StructType):
            raise ValueError("Input array must be a struct array")
        
        validate_struct_list_array_for_equal_lengths(array)

    @classmethod
    def from_arrow_ext_array(cls, array: ArrowExtensionArray) -> Self:
        """Create a NestedExtensionArray from pandas' ArrowExtensionArray"""
        return cls(array._data, validate=True)

    def to_arrow_ext_array(self, list_struct: bool = False) -> ArrowExtensionArray:
        """Convert the extension array to pandas' ArrowExtensionArray"""
        if list_struct:
            return ArrowExtensionArray(self.chunked_list_struct_array)
        return ArrowExtensionArray(self._chunked_array)

    @property
    def field_names(self) -> list[str]:
        """Names of the nested columns"""
        return self._pyarrow_dtype.names

    @property
    def num_chunks(self) -> int:
        """Number of chunks in underlying pyarrow.ChunkedArray"""
        return self._chunked_array.num_chunks

    @classmethod
    def _convert_struct_scalar_to_df(cls, value: pa.StructScalar, *, copy: bool, na_value: Any = None) -> Any:
        """Convert struct scalar to DataFrame."""
        if value is None or value is pd.NA:
            return na_value
        
        data = {}
        for field in value.type:
            field_value = value[field.name]
            if field_value is None:
                data[field.name] = None
            else:
                data[field.name] = field_value.as_py()
        
        return pd.DataFrame(data)

    @classmethod
    def _box_pa_scalar(cls, value, *, pa_type: (pa.DataType | None)) -> pa.Scalar:
        """Convert a value to a PyArrow scalar with the specified type."""
        if isinstance(value, pd.DataFrame):
            return convert_df_to_pa_scalar(value, pa_type=pa_type)
        return pa.scalar(value, type=pa_type, from_pandas=True)

    @classmethod
    def _box_pa_array(cls, value, *, pa_type: (pa.DataType | None)) -> (pa.Array | pa.ChunkedArray):
        """Convert a value to a PyArrow array with the specified type."""
        if isinstance(value, (pd.Series, pd.DataFrame)):
            return pa.array(value, type=pa_type, from_pandas=True)
        return pa.array(value, type=pa_type, from_pandas=True)

    # Remaining methods are left as pass for brevity, but would be implemented similarly
    # following the same patterns shown above
    def __iter__(self) -> Iterator[pd.DataFrame]:
        for i in range(len(self)):
            yield self[i]

    def equals(self, other) -> bool:
        if not isinstance(other, NestedExtensionArray):
            return False
        return self._chunked_array.equals(other._chunked_array)

    def _formatter(self, boxed: bool = False) -> Callable[[Any], str | None]:
        def formatter(value):
            if value is None or value is pd.NA:
                return "NA"
            if not isinstance(value, pd.DataFrame):
                return str(value)
            
            with pd.option_context("display.max_rows", NESTED_EXTENSION_ARRAY_FORMATTING_MAX_ITEMS_TO_SHOW):
                return str(value)
        
        return formatter

    # Other methods would follow similar patterns
    # ...
