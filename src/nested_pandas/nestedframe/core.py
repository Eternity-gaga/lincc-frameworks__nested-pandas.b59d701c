# typing.Self and "|" union syntax don't exist in Python 3.9
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas._libs import lib
from pandas._typing import Any, AnyAll, Axis, IndexLabel
from pandas.api.extensions import no_default
from pandas.core.computation.eval import Expr, ensure_scope

from nested_pandas.nestedframe.expr import (
    _identify_aliases,
    _NestResolver,
    _SeriesFromNest,
    _subexprs_by_nest,
)
from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.packer import pack, pack_lists, pack_sorted_df_into_struct

pd.set_option("display.max_rows", 30)
pd.set_option("display.min_rows", 5)


class NestedFrame(pd.DataFrame):
    """A Pandas Dataframe extension with support for nested structure.

    See https://pandas.pydata.org/docs/development/extending.html#subclassing-pandas-data-structures
    """
    __pandas_priority__ = 4500
    _metadata = ['_aliases']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aliases = {}

    @property
    def _constructor(self) -> Self:
        """Return the constructor for NestedFrame instances"""
        return NestedFrame

    @property
    def _constructor_expanddim(self) -> Self:
        """Return the constructor for NestedFrame instances (same as _constructor)"""
        return NestedFrame

    @property
    def all_columns(self) -> dict:
        """returns a dictionary of columns for each base/nested dataframe"""
        base_cols = [col for col in self.columns if not isinstance(self[col].dtype, NestedDtype)]
        nested_cols = [col for col in self.columns if isinstance(self[col].dtype, NestedDtype)]
        return {'base': base_cols, 'nested': nested_cols}

    @property
    def nested_columns(self) -> list:
        """retrieves the base column names for all nested dataframes"""
        return [col for col in self.columns if isinstance(self[col].dtype, NestedDtype)]

    def _repr_html_(self) -> (str | None):
        """Override html representation"""
        return super()._repr_html_()

    def _parse_hierarchical_components(self, delimited_path: str, delimiter: str='.') -> list[str]:
        """
        Given a string that may be a delimited path, parse it into its components,
        respecting backticks that are used to protect component names that may contain the delimiter.
        """
        if not isinstance(delimited_path, str):
            return [delimited_path]
        
        components = []
        current = []
        in_backtick = False
        
        for char in delimited_path:
            if char == '`':
                in_backtick = not in_backtick
            elif char == delimiter and not in_backtick:
                components.append(''.join(current))
                current = []
            else:
                current.append(char)
        
        if current:
            components.append(''.join(current))
            
        return components

    def _is_known_hierarchical_column(self, components: (list[str] | str)) -> bool:
        """Determine whether a string is a known hierarchical column name"""
        if isinstance(components, str):
            components = self._parse_hierarchical_components(components)
            
        if len(components) == 1:
            return components[0] in self.columns
        else:
            nest_name = components[0]
            if nest_name not in self.nested_columns:
                return False
            nested_col = components[1]
            return nested_col in self[nest_name].dtype.fields

    def _is_known_column(self, components: (list[str] | str)) -> bool:
        """Determine whether a list of field components describes a known column name"""
        return self._is_known_hierarchical_column(components)

    def __getitem__(self, item):
        """Adds custom __getitem__ behavior for nested columns"""
        if isinstance(item, str) and '.' in item:
            components = self._parse_hierarchical_components(item)
            if len(components) > 1 and components[0] in self.nested_columns:
                return self[components[0]].nested.get_field(components[1])
        return super().__getitem__(item)

    def __setitem__(self, key, value):
        """Adds custom __setitem__ behavior for nested columns"""
        if isinstance(key, str) and '.' in key:
            components = self._parse_hierarchical_components(key)
            if len(components) > 1 and components[0] in self.nested_columns:
                self[components[0]].nested.set_field(components[1], value)
                return
        super().__setitem__(key, value)

    def add_nested(self, obj, name: str, *, how: str='left', on: (None | str | list[str])=None, 
                  dtype: (NestedDtype | pd.ArrowDtype | pa.DataType | None)=None) -> Self:
        """Packs input object to a nested column and adds it to the NestedFrame"""
        if isinstance(obj, pd.DataFrame):
            if not obj.index.is_unique:
                packed = pack(obj, dtype=dtype)
            else:
                raise ValueError("DataFrame must have non-unique index values for packing")
        else:
            packed = pack_lists(obj, dtype=dtype)
            
        result = self.copy()
        result[name] = packed
        return result

    @classmethod
    def from_flat(cls, df, base_columns, nested_columns=None, on: (str | None)=None, name='nested'):
        """Creates a NestedFrame with base and nested columns from a flat dataframe"""
        if nested_columns is None:
            nested_columns = [col for col in df.columns if col not in base_columns]
            
        if on is not None:
            df = df.set_index(on)
            
        base_df = df[base_columns].drop_duplicates()
        nested_df = df[nested_columns]
        
        packed = pack(nested_df)
        result = cls(base_df)
        result[name] = packed
        return result

    @classmethod
    def from_lists(cls, df, base_columns=None, list_columns=None, name='nested'):
        """Creates a NestedFrame with base and nested columns from a flat dataframe with list columns"""
        if base_columns is None:
            base_columns = []
        if list_columns is None:
            list_columns = [col for col in df.columns if col not in base_columns]
            
        base_df = df[base_columns].copy()
        list_data = df[list_columns]
        
        packed = pack_lists(list_data)
        result = cls(base_df)
        result[name] = packed
        return result

    def eval(self, expr: str, *, inplace: bool=False, **kwargs) -> (Any | None):
        """Evaluate a string describing operations on NestedFrame columns"""
        scope = ensure_scope(level=1, global_dict=kwargs.get('global_dict'), local_dict=kwargs.get('local_dict'), resolvers=kwargs.get('resolvers'), target=self)
        
        # Handle nested column references
        expr_obj = Expr(expr, engine=kwargs.get('engine', 'python'), parser=kwargs.get('parser', 'pandas'))
        nest_names = self.extract_nest_names(expr)
        
        for nest_name in nest_names:
            if nest_name in self.nested_columns:
                scope.add_tmp(nest_name, self[nest_name].nested)
        
        result = expr_obj.evaluate(scope, resolvers=kwargs.get('resolvers'), **kwargs)
        
        if inplace:
            if isinstance(result, dict):
                for k, v in result.items():
                    self[k] = v
            else:
                raise ValueError("Cannot assign non-dict result inplace")
            return None
        else:
            return result

    def extract_nest_names(self, expr: str, local_dict=None, global_dict=None, resolvers=(), level: int=0, target=None, **kwargs) -> set[str]:
        """Parse expression and identify nested column references"""
        expr_obj = Expr(expr, engine=kwargs.get('engine', 'python'), parser=kwargs.get('parser', 'pandas'))
        names = set()
        
        for node in expr_obj.nodes:
            if hasattr(node, 'value') and isinstance(node.value, str):
                components = self._parse_hierarchical_components(node.value)
                if len(components) > 1 and components[0] in self.nested_columns:
                    names.add(components[0])
        
        return names

    def query(self, expr: str, *, inplace: bool=False, **kwargs) -> (NestedFrame | None):
        """Query the columns of a NestedFrame with a boolean expression"""
        mask = self.eval(expr, **kwargs)
        if inplace:
            self.drop(self.index[~mask], inplace=True)
            return None
        else:
            return self[mask]

    def _set_filtered_flat_df(self, nest_name, flat_df):
        """Set a filtered flat dataframe for a nested column"""
        if nest_name not in self.nested_columns:
            raise ValueError(f"Column {nest_name} is not a nested column")
        self[nest_name].nested._set_flat_df(flat_df)

    def _resolve_dropna_target(self, on_nested, subset):
        """resolves the target layer for a given set of dropna kwargs"""
        if on_nested is not False:
            if isinstance(subset, str):
                components = self._parse_hierarchical_components(subset)
                if len(components) > 1 and components[0] != on_nested:
                    raise ValueError("on_nested and subset must reference the same nested column")
            return on_nested
        return None

    def dropna(self, *, axis: Axis=0, how: (AnyAll | lib.NoDefault)=no_default, 
              thresh: (int | lib.NoDefault)=no_default, on_nested: bool=False, 
              subset: (IndexLabel | None)=None, inplace: bool=False, 
              ignore_index: bool=False) -> (NestedFrame | None):
        """Remove missing values for one layer of the NestedFrame"""
        target_nest = self._resolve_dropna_target(on_nested, subset)
        
        if target_nest:
            if subset is None:
                subset = [f"{target_nest}.{col}" for col in self[target_nest].dtype.fields]
            else:
                if isinstance(subset, str):
                    subset = [subset]
                subset = [col if '.' in col else f"{target_nest}.{col}" for col in subset]
        
        if subset is not None:
            subset = [self._parse_hierarchical_components(col) for col in subset]
            cols_to_check = []
            for components in subset:
                if len(components) == 1:
                    cols_to_check.append(components[0])
                else:
                    nest_name = components[0]
                    nested_col = components[1]
                    cols_to_check.append(f"{nest_name}.{nested_col}")
            
            mask = pd.Series(True, index=self.index)
            for col in cols_to_check:
                if '.' in col:
                    nest_name, nested_col = col.split('.', 1)
                    mask &= ~self[nest_name].nested.get_field(nested_col).isna()
                else:
                    mask &= ~self[col].isna()
        else:
            mask = ~self.isna().any(axis=1)
        
        if inplace:
            self.drop(self.index[~mask], inplace=True)
            return None
        else:
            return self[mask]

    def sort_values(self, by, *, axis=0, ascending=True, inplace=False,
                  kind='quicksort', na_position='last', ignore_index=False, key=None):
        """Sort by the values along either axis"""
        if isinstance(by, str):
            by = [by]
            
        nest_cols = []
        base_cols = []
        
        for col in by:
            components = self._parse_hierarchical_components(col)
            if len(components) > 1 and components[0] in self.nested_columns:
                nest_cols.append(col)
            else:
                base_cols.append(col)
                
        if nest_cols and base_cols:
            raise ValueError("Cannot sort by both base and nested columns simultaneously")
            
        if nest_cols:
            # For nested sorting, we need to implement custom logic
            # Here we'll just sort by the first value in each nested array
            sort_keys = []
            for col in nest_cols:
                components = self._parse_hierarchical_components(col)
                nest_name = components[0]
                nested_col = components[1]
                first_values = self[nest_name].nested.get_field(nested_col).apply(
                    lambda x: x[0] if isinstance(x, (list, np.ndarray)) and len(x) > 0 else np.nan
                )
                sort_keys.append(first_values)
                
            sorted_idx = pd.MultiIndex.from_arrays(sort_keys).argsort()
            result = self.iloc[sorted_idx]
        else:
            result = super().sort_values(
                by=base_cols, axis=axis, ascending=ascending,
                kind=kind, na_position=na_position, ignore_index=ignore_index, key=key
            )
            
        if inplace:
            self.update(result)
            return None
        else:
            return result

    def reduce(self, func, *args, infer_nesting=True, **kwargs) -> NestedFrame:
        """Apply a function to each top-level row of the NestedFrame"""
        # Prepare input data
        input_data = {}
        for arg in args:
            if '.' in arg:
                components = self._parse_hierarchical_components(arg)
                if len(components) > 1 and components[0] in self.nested_columns:
                    input_data[arg] = self[components[0]].nested.get_field(components[1])
                else:
                    input_data[arg] = self[arg]
            else:
                input_data[arg] = self[arg]
                
        # Apply function
        results = []
        for idx in range(len(self)):
            row_data = {k: v.iloc[idx] if hasattr(v, 'iloc') else v[idx] for k, v in input_data.items()}
            result = func(**row_data, **kwargs)
            results.append(result)
            
        # Process results
        if all(isinstance(r, dict) for r in results):
            output = {}
            for key in results[0].keys():
                output[key] = [r[key] for r in results]
                
            if infer_nesting:
                nested_cols = {}
                for col in list(output.keys()):
                    if '.' in col:
                        nest_name, nested_col = col.split('.', 1)
                        if nest_name not in nested_cols:
                            nested_cols[nest_name] = {}
                        nested_cols[nest_name][nested_col] = output.pop(col)
                
                for nest_name, nest_data in nested_cols.items():
                    output[nest_name] = pack_sorted_df_into_struct(pd.DataFrame(nest_data))
                    
            return NestedFrame(output)
        else:
            return NestedFrame({'result': results})

    def to_parquet(self, path, by_layer=False, **kwargs) -> None:
        """Write NestedFrame to parquet file(s)"""
        if by_layer:
            os.makedirs(path, exist_ok=True)
            
            # Write base layer
            base_cols = self.all_columns['base']
            if base_cols:
                base_df = self[base_cols]
                base_df.to_parquet(os.path.join(path, 'base.parquet'), engine='pyarrow', **kwargs)
                
            # Write nested layers
            for nest_name in self.all_columns['nested']:
                nest_df = self[nest_name].nested.to_frame()
                nest_df.to_parquet(os.path.join(path, f'{nest_name}.parquet'), engine='pyarrow', **kwargs)
        else:
            super().to_parquet(path, engine='pyarrow', **kwargs)
