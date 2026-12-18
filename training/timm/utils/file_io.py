"""File I/O helpers with optional Google Cloud Storage support."""

import glob
import os
import shutil
from typing import Optional

_GFILE = None
_GFILE_IMPORT_ERROR = None


def is_gcs_path(path: Optional[str]) -> bool:
    return isinstance(path, str) and path.startswith('gs://')


def _get_gfile():
    global _GFILE, _GFILE_IMPORT_ERROR
    if _GFILE is not None:
        return _GFILE
    if _GFILE_IMPORT_ERROR is not None:
        raise RuntimeError(
            'GCS paths require tensorflow with tf.io.gfile support. '
            'Install tensorflow-cpu or tensorflow to use gs:// paths.'
        ) from _GFILE_IMPORT_ERROR
    try:
        import tensorflow as tf
    except ImportError as e:
        _GFILE_IMPORT_ERROR = e
        raise RuntimeError(
            'GCS paths require tensorflow with tf.io.gfile support. '
            'Install tensorflow-cpu or tensorflow to use gs:// paths.'
        ) from e
    _GFILE = tf.io.gfile
    return _GFILE


def path_join(path: str, *paths: str) -> str:
    if is_gcs_path(path):
        joined = path.rstrip('/')
        for p in paths:
            if not p:
                continue
            joined = joined + '/' + str(p).strip('/')
        return joined
    return os.path.join(path, *paths)


def path_exists(path: str) -> bool:
    if is_gcs_path(path):
        return _get_gfile().exists(path)
    return os.path.exists(path)


def path_is_file(path: str) -> bool:
    if is_gcs_path(path):
        gfile = _get_gfile()
        return gfile.exists(path) and not gfile.isdir(path)
    return os.path.isfile(path)


def path_makedirs(path: str, exist_ok: bool = True):
    if is_gcs_path(path):
        gfile = _get_gfile()
        if exist_ok and gfile.exists(path):
            return
        gfile.makedirs(path)
        return
    os.makedirs(path, exist_ok=exist_ok)


def open_file(path: str, mode: str = 'r'):
    if is_gcs_path(path):
        return _get_gfile().GFile(path, mode)
    return open(path, mode)


def path_remove(path: str):
    if is_gcs_path(path):
        _get_gfile().remove(path)
        return
    os.remove(path)


def path_copy(src: str, dst: str):
    if not is_gcs_path(src) and not is_gcs_path(dst):
        shutil.copy2(src, dst)
        return

    if is_gcs_path(src) or is_gcs_path(dst):
        gfile = _get_gfile()
        try:
            gfile.copy(src, dst, overwrite=True)
            return
        except TypeError:
            if gfile.exists(dst):
                gfile.remove(dst)
            gfile.copy(src, dst)
            return
        except Exception:
            # Some gfile backends do not support cross-filesystem copy.
            pass

    with open_file(src, 'rb') as src_file:
        with open_file(dst, 'wb') as dst_file:
            shutil.copyfileobj(src_file, dst_file, length=16 * 1024 * 1024)


def path_replace(src: str, dst: str):
    if not is_gcs_path(src) and not is_gcs_path(dst):
        os.replace(src, dst)
        return

    if is_gcs_path(src) and is_gcs_path(dst):
        gfile = _get_gfile()
        try:
            gfile.rename(src, dst, overwrite=True)
            return
        except TypeError:
            if gfile.exists(dst):
                gfile.remove(dst)
            gfile.rename(src, dst)
            return

    path_copy(src, dst)
    path_remove(src)


def path_glob(path_pattern: str):
    if is_gcs_path(path_pattern):
        return _get_gfile().glob(path_pattern)
    return glob.glob(path_pattern)
