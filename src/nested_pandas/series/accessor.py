# Python 3.9 doesn't support "|" for types
from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Mapping
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import ArrayLike
from pandas.api.extensions import register_series_accessor

from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.packer import pack_sorted_df_into_struct

__all__ = ["NestSeriesAccessor"]


@register_series_accessor("nest")
class NestSeriesAccessor(Mapping):
    """Accessor for operations on Series of NestedDtype

    This accessor implements `MutableMapping` interface over the fields of the
    struct, so you can access, change and delete the fields as if it was a
    dictionary, with `[]`, `[] =` and `del` operators.
    """

    def __init__(self, series):
        self._series = series
        self._check_series(series)

    @staticmethod
    def _check_series(series):
        if not isinstance(series.dtype, NestedDtype):
            raise AttributeError("Can only use .nest accessor with a NestedDtype")

    def to_lists(self, fields: (list[str] | None)=None) -> pd.DataFrame:
        if fields is None:
            fields = self.fields
        return pd.DataFrame({field: self.get_list_series(field) for field in fields})

    def to_flat(self, fields: (list[str] | None)=None) -> pd.DataFrame:
        if fields is None:
            fields = self.fields
        return pd.DataFrame({field: self.get_flat_series(field) for field in fields})

    @property
    def list_lengths(self) -> list[int]:
        return [len(lst) for lst in self._series]

    @property
    def flat_length(self) -> int:
        return sum(self.list_lengths)

    @property
    def fields(self) -> list[str]:
        return list(self._series.dtype.fields.keys())

    def with_field(self, field: str, value: ArrayLike) -> pd.Series:
        return self.with_flat_field(field, value)

    def with_flat_field(self, field: str, value: ArrayLike) -> pd.Series:
        flat_df = self.to_flat()
        flat_df[field] = value
        return pack_sorted_df_into_struct(flat_df, self.list_lengths)

    def with_list_field(self, field: str, value: ArrayLike) -> pd.Series:
        if len(value) != len(self._series):
            raise ValueError("Length of value must match length of series")
        new_series = self._series.copy()
        new_series[field] = value
        return new_series

    def with_filled_field(self, field: str, value: ArrayLike) -> pd.Series:
        if len(value) != len(self._series):
            raise ValueError("Length of value must match length of series")
        filled_values = [np.full(len(lst), val) for lst, val in zip(self._series, value)]
        return self.with_list_field(field, filled_values)

    def without_field(self, field: (str | list[str])) -> pd.Series:
        if isinstance(field, str):
            field = [field]
        remaining_fields = [f for f in self.fields if f not in field]
        if not remaining_fields:
            raise ValueError("Cannot remove all fields from nested series")
        return self[remaining_fields]

    def query_flat(self, query: str) -> pd.Series:
        flat_df = self.to_flat()
        mask = flat_df.eval(query)
        return self._series[mask]

    def get_flat_index(self) -> pd.Index:
        return pd.RangeIndex(self.flat_length)

    def get_flat_series(self, field: str) -> pd.Series:
        return pd.Series(np.concatenate([lst[field] for lst in self._series]), index=self.get_flat_index())

    def get_list_series(self, field: str) -> pd.Series:
        return pd.Series([lst[field] for lst in self._series], index=self._series.index)

    def __getitem__(self, key: (str | list[str])) -> pd.Series:
        if isinstance(key, str):
            return self.get_list_series(key)
        else:
            new_series = self._series.copy()
            new_series = new_series.apply(lambda x: {k: x[k] for k in key})
            return new_series

    def __setitem__(self, key: str, value: ArrayLike) -> None:
        if len(value) == self.flat_length:
            self._series = self.with_flat_field(key, value)
        elif len(value) == len(self._series):
            self._series = self.with_list_field(key, value)
        else:
            raise ValueError("Length of value must match either flat or list length")

    def __iter__(self) -> Generator[str, None, None]:
        yield from self.fields

    def __len__(self) -> int:
        return len(self.fields)

    def __eq__(self, other) -> bool:
        if not isinstance(other, NestSeriesAccessor):
            return False
        return self._series.equals(other._series)

    def clear(self) -> None:
        raise NotImplementedError("Cannot remove all nested fields from the nested series")
