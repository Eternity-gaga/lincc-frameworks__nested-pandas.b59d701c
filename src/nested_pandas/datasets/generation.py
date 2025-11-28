import numpy as np

from nested_pandas import NestedFrame


def generate_data(n_base, n_layer, seed=None) ->NestedFrame:
    """Generates a toy dataset.

    Parameters
    ----------
    n_base : int
        The number of rows to generate for the base layer
    n_layer : int, or dict
        The number of rows per n_base row to generate for a nested layer.
        Alternatively, a dictionary of layer label, layer_size pairs may be
        specified to created multiple nested columns with custom sizing.
    seed : int
        A seed to use for random generation of data

    Returns
    -------
    NestedFrame
        The constructed NestedFrame.

    Examples
    --------
    >>> nested_pandas.datasets.generate_data(10,100)
    >>> nested_pandas.datasets.generate_data(10, {"nested_a": 100, "nested_b": 200})
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate base layer data
    base_data = {
        'id': np.arange(n_base),
        'value': np.random.rand(n_base),
        'category': np.random.choice(['A', 'B', 'C'], size=n_base)
    }
    
    # Handle different types of n_layer input
    if isinstance(n_layer, int):
        layers = {'nested': n_layer}
    else:
        layers = n_layer
    
    # Generate nested data for each layer
    nested_data = {}
    for layer_name, layer_size in layers.items():
        nested_values = []
        for i in range(n_base):
            nested_dict = {
                f'{layer_name}_id': np.arange(layer_size),
                f'{layer_name}_value': np.random.rand(layer_size),
                f'{layer_name}_flag': np.random.choice([True, False], size=layer_size)
            }
            nested_values.append(nested_dict)
        nested_data[layer_name] = nested_values
    
    # Create and return NestedFrame
    return NestedFrame(base_data, nested_data)


def generate_parquet_file(n_base, n_layer, path, file_per_layer=False, seed=None):
    """Generates a toy dataset and outputs it to one or more parquet files.

    Parameters
    ----------
    n_base : int
        The number of rows to generate for the base layer
    n_layer : int, or dict
        The number of rows per n_base row to generate for a nested layer.
        Alternatively, a dictionary of layer label, layer_size pairs may be
        specified to created multiple nested columns with custom sizing.
    path : str,
        The path to the parquet file to write to if `file_per_layer` is `False`,
        and otherwise the path to the directory to write the parquet file for
        each layer.
    file_per_layer : bool, default=False
        If True, write each layer to its own parquet file. Otherwise, write
        the generated to a single parquet file representing a nested dataset.
    seed : int, default=None
        A seed to use for random generation of data

    Returns
    -------
    None
    """
    nf = generate_data(n_base, n_layer, seed)
    nf.to_parquet(path, by_layer=file_per_layer)
