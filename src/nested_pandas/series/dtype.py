# Use Self, which is not available until Python 3.11
from __future__ import annotations

from collections.abc import Mapping

# We use Type, because we must use "type" as an attribute name
from typing import Type, cast  # noqa: UP035

import pandas as pd
import pyarrow as pa
from pandas import ArrowDtype
from pandas.api.extensions import register_extension_dtype
from pandas.core.arrays import ExtensionArray
from pandas.core.dtypes.base import ExtensionDtype

from nested_pandas.series.utils import is_pa_type_a_list

__all__ = ["NestedDtype"]


@register_extension_dtype
class NestedDtype(ExtensionDtype):
    """Data type to handle packed time series data"""
    _metadata = 'pyarrow_dtype',
    """Attributes to use as metadata for __eq__ and __hash__"""

    @property
    def na_value(self) -> Type[pd.NA]:
        """The missing value for this dtype"""
        return pd.NA

    type = pd.DataFrame
    """The type of the array's elements, always pd.DataFrame"""

    @property
    def name(self) -> str:
        """The string representation of the nested type"""
        fields = []
        for field in self.pyarrow_dtype:
            field_name = field.name
            field_type = field.type
            if not is_pa_type_a_list(field_type):
                raise ValueError(f"Field {field_name} is not a list type")
            item_type = field_type.value_type
            fields.append(f"{field_name}: [{item_type}]")
        return f"nested<{', '.join(fields)}>"

    @classmethod
    def construct_array_type(cls) -> Type[ExtensionArray]:
        """Corresponded array type, always NestedExtensionArray"""
        from nested_pandas.series.ext_array import NestedExtensionArray
        return NestedExtensionArray

    @classmethod
    def construct_from_string(cls, string: str) -> Self:
        """Construct NestedDtype from a string representation."""
        if not string.startswith("nested<") or not string.endswith(">"):
            raise TypeError(f"Invalid nested type string: {string}")
        
        fields_str = string[7:-1]
        fields = {}
        for field_str in fields_str.split(","):
            field_str = field_str.strip()
            if not field_str:
                continue
            name_type = field_str.split(":")
            if len(name_type) != 2:
                raise TypeError(f"Invalid field specification: {field_str}")
            name = name_type[0].strip()
            type_str = name_type[1].strip()
            if not type_str.startswith("[") or not type_str.endswith("]"):
                raise TypeError(f"Invalid type specification: {type_str}")
            type_str = type_str[1:-1]
            try:
                pa_type = getattr(pa, type_str)()
            except AttributeError:
                raise TypeError(f"Unsupported pyarrow type: {type_str}")
            fields[name] = pa_type
        
        return cls.from_fields(fields)

    def _get_common_dtype(self, dtypes: list) -> None:
        """Not implemented for NestedDtype"""
        return None

    def __from_arrow__(self, array: (pa.Array | pa.ChunkedArray)) -> ExtensionArray:
        """Construct a NestedExtensionArray from a pyarrow array."""
        array_type = self.construct_array_type()
        return array_type._from_sequence(array, dtype=self)

    pyarrow_dtype: pa.StructType

    def __init__(self, pyarrow_dtype: pa.DataType) -> None:
        """Initialize NestedDtype with a pyarrow dtype."""
        self.pyarrow_dtype = self._validate_dtype(pyarrow_dtype)

    @classmethod
    def from_fields(cls, fields: Mapping[str, pa.DataType]) -> Self:
        """Make NestedDtype from a mapping of field names and list item types."""
        pa_fields = {}
        for name, dtype in fields.items():
            if not isinstance(dtype, pa.DataType):
                raise TypeError(f"Field {name} must be a pyarrow DataType")
            pa_fields[name] = pa.list_(dtype)
        return cls(pa.struct(pa_fields))

    @staticmethod
    def _validate_dtype(pyarrow_dtype: pa.DataType) -> pa.StructType:
        """Validate that the pyarrow dtype is a valid nested type."""
        if not isinstance(pyarrow_dtype, pa.StructType):
            raise ValueError("NestedDtype must be a pyarrow StructType")
        
        for field in pyarrow_dtype:
            if not is_pa_type_a_list(field.type):
                raise ValueError(f"Field {field.name} must be a list type")
        
        return cast(pa.StructType, pyarrow_dtype)

    @property
    def fields(self) -> dict[str, pa.DataType]:
        """The mapping of field names and their item types."""
        return {
            field.name: field.type.value_type 
            for field in self.pyarrow_dtype
        }

    @property
    def field_names(self) -> list[str]:
        """The list of field names of the nested type"""
        return [field.name for field in self.pyarrow_dtype]

    @classmethod
    def from_pandas_arrow_dtype(cls, pandas_arrow_dtype: ArrowDtype):
        """Construct NestedDtype from a pandas.ArrowDtype."""
        if not isinstance(pandas_arrow_dtype.pyarrow_dtype, pa.StructType):
            raise ValueError("ArrowDtype must be a pyarrow StructType")
        return cls(pandas_arrow_dtype.pyarrow_dtype)

    def to_pandas_arrow_dtype(self) -> ArrowDtype:
        """Convert NestedDtype to a pandas.ArrowDtype."""
        return ArrowDtype(self.pyarrow_dtype)
