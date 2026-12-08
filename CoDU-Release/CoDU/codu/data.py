from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import os
import warnings
from .config import (
    PACKED_DATA_KEY,
    PACKED_LABEL_COLUMN,
)


def load_dataset(path, x_key='X', y_key='Y'):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Dataset not found:\n{path}')
    data = loadmat(path)
    available = [k for k in data.keys() if not k.startswith('__')]
    if len(available) == 0:
        raise ValueError('No user variables were found in the .mat file.')

    def _shape_of(key):
        try:
            return tuple(np.asarray(data[key]).shape)
        except Exception:
            return None
    if PACKED_DATA_KEY is not None and PACKED_DATA_KEY in data:
        packed = np.asarray(data[PACKED_DATA_KEY])
        if not np.issubdtype(packed.dtype, np.number):
            raise TypeError(f"Packed variable '{PACKED_DATA_KEY}' must be numeric, got dtype={packed.dtype}.")
        if packed.ndim != 2:
            raise ValueError(f"Packed variable '{PACKED_DATA_KEY}' must be 2-D, got shape={packed.shape}.")
        if packed.shape[1] < 2:
            raise ValueError(f"Packed variable '{PACKED_DATA_KEY}' must contain at least one feature column and one label column.")
        label_col = int(PACKED_LABEL_COLUMN)
        if label_col < 0:
            label_col += packed.shape[1]
        if not 0 <= label_col < packed.shape[1]:
            raise IndexError(f'PACKED_LABEL_COLUMN={PACKED_LABEL_COLUMN} is invalid for packed shape={packed.shape}.')
        y = np.asarray(packed[:, label_col]).reshape(-1)
        X = np.delete(packed, label_col, axis=1).astype(np.float64, copy=False)
        resolved_x_key = PACKED_DATA_KEY
        resolved_y_key = f'{PACKED_DATA_KEY}[:, {PACKED_LABEL_COLUMN}]'
    else:
        x_candidates = []
        for key in [x_key, 'X', 'fea', 'data', 'features', 'Feature', 'Data', 'x']:
            if key is not None and key not in x_candidates:
                x_candidates.append(key)
        y_candidates = []
        for key in [y_key, 'Y', 'gt', 'gnd', 'label', 'labels', 'Label', 'y']:
            if key is not None and key not in y_candidates:
                y_candidates.append(key)
        resolved_x_key = next((k for k in x_candidates if k in data), None)
        resolved_y_key = next((k for k in y_candidates if k in data), None)
        if resolved_y_key is None:
            label_like = []
            for k in available:
                arr = np.asarray(data[k])
                if not np.issubdtype(arr.dtype, np.number):
                    continue
                if arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape):
                    label_like.append(k)
            if len(label_like) == 1:
                resolved_y_key = label_like[0]
        if resolved_x_key is None and resolved_y_key is not None:
            y_tmp = np.asarray(data[resolved_y_key]).reshape(-1)
            n_y = len(y_tmp)
            feature_like = []
            for k in available:
                if k == resolved_y_key:
                    continue
                arr = np.asarray(data[k])
                if not np.issubdtype(arr.dtype, np.number):
                    continue
                if arr.ndim != 2:
                    continue
                if arr.shape[0] == n_y or arr.shape[1] == n_y:
                    feature_like.append(k)
            if len(feature_like) == 1:
                resolved_x_key = feature_like[0]
        if resolved_x_key is None or resolved_y_key is None:
            shape_info = ', '.join((f'{k}: {_shape_of(k)}' for k in available))
            raise KeyError(f'Could not identify the feature/label variables.\nRequested X_KEY={x_key!r}, Y_KEY={y_key!r}.\nAvailable variables: {shape_info}\nFor a packed matrix, set PACKED_DATA_KEY and PACKED_LABEL_COLUMN in CONFIG.')
        X_raw = np.asarray(data[resolved_x_key])
        y_raw = np.asarray(data[resolved_y_key])
        if X_raw.ndim != 2:
            raise ValueError(f'X must be 2-D, got shape={X_raw.shape}')
        if y_raw.ndim == 1 or (y_raw.ndim == 2 and 1 in y_raw.shape):
            y = y_raw.reshape(-1)
        elif y_raw.ndim == 2:
            if y_raw.shape[0] in X_raw.shape:
                y = np.argmax(y_raw, axis=1)
            elif y_raw.shape[1] in X_raw.shape:
                y = np.argmax(y_raw, axis=0)
            else:
                raise ValueError(f'Cannot interpret Y shape={y_raw.shape} with X shape={X_raw.shape}.')
        else:
            raise ValueError(f'Unsupported label array shape={y_raw.shape}')
        X = np.asarray(X_raw, dtype=np.float64)
        if X.shape[0] != len(y):
            if X.shape[1] == len(y):
                X = X.T
            else:
                raise ValueError(f'X shape {X.shape} is inconsistent with y length {len(y)}')
        y = np.asarray(y).reshape(-1)
    if not np.all(np.isfinite(X)):
        warnings.warn('NaN/Inf detected. Invalid values will be replaced by feature medians.')
        for j in range(X.shape[1]):
            col = X[:, j]
            finite = np.isfinite(col)
            if not np.any(finite):
                X[:, j] = 0.0
            else:
                med = np.median(col[finite])
                col[~finite] = med
                X[:, j] = col
    if not np.all(np.isfinite(y)):
        raise ValueError('Labels contain NaN/Inf values.')
    (unique_y, y_encoded) = np.unique(y, return_inverse=True)
    if len(unique_y) < 2:
        raise ValueError(f'Only {len(unique_y)} unique label was found; check PACKED_LABEL_COLUMN.')
    return (X, y_encoded.astype(np.int64), unique_y)


def preprocess_data(X):
    return MinMaxScaler().fit_transform(X)
