"""
This module implements routines for reading and writing LEGEND Data Objects in
HDF5 files.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from inspect import signature
from pathlib import Path
from typing import Any, Literal

import h5py
from lgdo import types
from numpy.typing import ArrayLike

from . import _serializers, utils
from .core import read
from .exceptions import LH5DecodeError

log = logging.getLogger(__name__)


class LH5Store:
    """
    Class to represent a store of LEGEND HDF5 files. The two main methods
    implemented by the class are :meth:`read` and :meth:`write`.

    ..important::
        ``h5py`` file objects are not closed until all references are deleted.
        It is strongly recommended to use the ``LH5Store`` as a context manager
        to ensure that files are closed, and to not directly access ``h5py`` objects!

    Examples
    --------
    >>> from lh5 import LH5Store
    >>> with LH5Store() as store:
    >>>     obj = store.read("/geds/waveform", "file.lh5")
    >>>     type(obj)
    lgdo.waveformtable.WaveformTable
    """

    def __init__(
        self,
        base_path: str | Path = "",
        keep_open: bool | int = False,
        locking: bool = False,
        default_mode: str = "r",
    ) -> None:
        """
        Parameters
        ----------
        base_path
            directory path to prepend to LH5 files.
        keep_open
            whether to keep files open by storing the :mod:`h5py` objects as
            class attributes. If ``keep_open`` is an ``int``, keep only the
            ``n`` most recently opened files; if ``True``, no limit
        locking
            whether to lock files when reading
        default_mode
            default mode in which to open files with this ``LH5Store``. This can
            be overridden by the `mode` argument in :meth:`read` and :meth:`write`

            - ``write_safe`` or ``w``: only proceed with writing if the
              object does not already exist in the file or if the object was
              modified since the file was opened and cached (this can include
              objects that were modified using a different wo_mode). If the
              object was created/modified, instead use ``append`` mode.
            - ``append`` or ``a``: append along axis 0 (the first dimension)
              of array-like objects and array-like subfields of structs.
              :class:`~.lgdo.scalar.Scalar` objects get overwritten.
            - ``overwrite`` or ``o``: replace data in the file if present,
              starting from `write_start`. Note: overwriting with `write_start` =
              end of array is the same as ``append``.
            - ``overwrite_file`` or ``of``: delete file if present prior to
              writing to it if the file is not already open. `write_start` should
              be 0 (it's ignored). Writes to an already-opened file will use ``append``.
            - ``append_column`` or ``ac``: append fields/columns from an
              :class:`~.lgdo.struct.Struct` `obj` (and derived types such as
              :class:`~.lgdo.table.Table`) only if there is an existing
              :class:`~.lgdo.struct.Struct` in the `lh5_file` with the same `name`.
              If there are matching fields, it errors out. If appending to a
              ``Table`` and the size of the new column is different from the size
              of the existing table, it errors out.

            .. attention::
                ``write_safe`` and ``overwrite_file`` behaviors depend on the
                ``keep_open`` argument. If ``keep_open=False``, the file will
                be reopened every time it is accessed (even for reading!); this
                means that ``of`` will delete the file, and ``w`` will not allow
                further modifications to objects. If ``keep_open=True``, the
                ``of`` overwrite will only happen on the first access, and subsequent
                accesses will allow modifications to objects written while file stays
                open in ``w``. If ``keep_open`` defines a finite cache, if the
                file is removed from the cache and re-opened, it will be overwritten
                in ``of`` and modifications disallowed in ``w``!


        """
        self.base_path = Path(os.path.expandvars(base_path)).resolve()
        if not self.base_path.exists():
            msg = f"base path {self.base_path} does not exist"
            raise FileNotFoundError(msg)

        self.keep_open = keep_open
        self.locking = locking
        self._file_cache = OrderedDict()
        self.default_mode = utils.normalize_womode(default_mode)

    def gimme_file(
        self,
        lh5_file: str | Path | h5py.File,
        mode: str | None = None,
        page_buffer: int = 0,
        **file_kwargs,
    ) -> h5py.File:
        """Returns a :mod:`h5py` file object from the store or creates a new one.

        Parameters
        ----------
        lh5_file
            LH5 file name.
        mode
            mode in which to open file. See :class:`h5py.File` documentation. If
            ``None``, use default provided at construction
        page_buffer
            enable paged aggregation with a buffer of this size in bytes.
            Only used when creating a new file. Useful when writing a file
            with a large number of small datasets. This is a short-hand for
            ``(fs_strategy="page", fs_page_size=page_buffer)``
        file_kwargs
            Keyword arguments for :class:`h5py.File`
        """
        if isinstance(lh5_file, h5py.File):
            return lh5_file

        lh5_file = str(Path(lh5_file))
        full_path = self.base_path.joinpath(lh5_file)

        if mode is None:
            if self.default_mode == "r":
                mode = "r"
            elif self.default_mode == "of" and full_path not in self._file_cache:
                mode = "w"
            else:
                mode = "a"

        if mode == "r":
            file_kwargs["locking"] = self.locking

        if full_path in self._file_cache:
            self._file_cache.move_to_end(full_path)
            return self._file_cache[full_path][0]

        file_exists = full_path.exists()
        if mode != "r":
            directory = full_path.parent
            if directory != "" and not full_path.parent.exists():
                log.debug(f"making path {directory}")
                directory.mkdir(parents=True, exist_ok=True)

        if mode == "r" and not file_exists:
            msg = f"file {full_path} not found"
            raise FileNotFoundError(msg)
        if not file_exists:
            mode = "w"

        if mode != "r" and file_exists:
            log.debug(f"opening existing file {full_path} in mode '{mode}'")

        if page_buffer > 0 and (not full_path.is_file() or mode == "w"):
            file_kwargs.update(
                {
                    "fs_strategy": "page",
                    "fs_page_size": page_buffer,
                }
            )

        try:
            h5f = h5py.File(full_path, mode, **file_kwargs)
        except (OSError, FileExistsError) as oe:
            # this error can indicate file corruption and prevent file truncation
            # so we will manually recreate the file
            if mode == "w" and "wrong version number in object header" in str(oe):
                full_path.unlink()
                h5f = h5py.File(full_path, "w", **file_kwargs)
            else:
                raise LH5DecodeError(oe, full_path) from oe

        if self.keep_open:
            if self.keep_open is not True and len(self._file_cache) >= self.keep_open:
                self._file_cache.popitem(last=False)[1][0].close()
            self._file_cache[full_path] = (h5f, set())

        return h5f

    def _is_modified(
        self, file_path: str | Path | h5py.File, name: str, group: str | h5py.Group
    ) -> bool:
        """Check if a group or dataset has been modified using the file cache. This is
        used to enable multiple write operations to a newly created object in ``w`` mode"""
        if isinstance(file_path, h5py.File):
            file_path = file_path.filename

        lh5_file = str(Path(file_path))
        full_path = self.base_path.joinpath(lh5_file)
        if full_path not in self._file_cache:
            return False

        name = name.strip("/ ")
        group = (group.name if isinstance(group, h5py.Group) else group).strip("/ ")
        obj_name = f"{group}/{name}" if group else name
        return obj_name in self._file_cache[full_path][1]

    def _set_modified(
        self, file_path: str | Path | h5py.File, name: str, group: str | h5py.Group
    ) -> None:
        """Mark a group or dataset as modified in the file cache."""
        if isinstance(file_path, h5py.File):
            file_path = file_path.filename

        lh5_file = str(Path(file_path))
        full_path = self.base_path.joinpath(lh5_file)
        if full_path not in self._file_cache:
            return

        name = name.strip("/ ")
        group = (group.name if isinstance(group, h5py.Group) else group).strip("/ ")
        obj_name = f"{group}/{name}" if group else name
        self._file_cache[full_path][1].add(obj_name)

    def gimme_group(
        self,
        group: str | h5py.Group,
        base_group: h5py.Group,
        grp_attrs: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> h5py.Group:
        """
        Returns an existing :class:`h5py` group from a base group or creates a new one.

        See Also
        --------
        .utils.get_h5_group
        """
        return utils.get_h5_group(group, base_group, grp_attrs, overwrite)

    def get_buffer(
        self,
        name: str,
        lh5_file: str | Path | h5py.File | Sequence[str | Path | h5py.File],
        size: int | None = None,
        field_mask: Mapping[str, bool] | Sequence[str] | None = None,
    ) -> types.LGDO:
        """Returns an LH5 object appropriate for use as a pre-allocated buffer
        in a read loop. Sets size to `size` if object has a size.
        """
        obj = self.read(name, lh5_file, n_rows=0, field_mask=field_mask)
        if hasattr(obj, "resize") and size is not None:
            obj.resize(new_size=size)
        return obj

    def read(
        self,
        name: str,
        lh5_file: str | Path | h5py.File | Sequence[str | Path | h5py.File],
        start_row: int = 0,
        n_rows: int = sys.maxsize,
        idx: ArrayLike = None,
        use_h5idx: bool = False,
        field_mask: Mapping[str, bool] | Sequence[str] | None = None,
        obj_buf: types.LGDO = None,
        obj_buf_start: int = 0,
        decompress: bool = True,
        **file_kwargs,
    ) -> tuple[types.LGDO, int]:
        """Read LH5 object data from a file in the store.

        See Also
        --------
        .core.read
        """
        if use_h5idx:
            log.warning("use_h5idx is deprecated and has no effect.")

        # grab files from store
        if isinstance(lh5_file, (str, Path, h5py.File)):
            h5f = self.gimme_file(lh5_file, **file_kwargs)
        else:
            h5f = [self.gimme_file(f, **file_kwargs) for f in lh5_file]
        return read(
            name,
            h5f,
            start_row=start_row,
            n_rows=n_rows,
            idx=idx,
            field_mask=field_mask,
            obj_buf=obj_buf,
            obj_buf_start=obj_buf_start,
            decompress=decompress,
        )

    def write(
        self,
        obj: types.LGDO,
        name: str,
        lh5_file: str | Path | h5py.File,
        group: str | h5py.Group = "/",
        start_row: int = 0,
        n_rows: int | None = None,
        wo_mode: str | None = None,
        write_start: int = 0,
        page_buffer: int = 0,
        **h5py_kwargs,
    ) -> None:
        """Write an LGDO into an LH5 file.

        See Also
        --------
        .core.write
        """
        wo_mode = utils.normalize_womode(wo_mode)
        if wo_mode is None:
            wo_mode = self.default_mode
            if wo_mode == "r" or (
                wo_mode == "of"
                and self.base_path.joinpath(lh5_file) in self._file_cache
            ):
                wo_mode = "a"
        if wo_mode == "of":
            write_start = 0

        # If group/dataset has been modified, switch to append to allow further modifications
        if wo_mode == "w" and self._is_modified(lh5_file, name, group):
            wo_mode = "a"

        # "mode" is for the h5df.File and wo_mode is for this function
        # In hdf5, 'a' is really "modify" -- in addition to appending, you can
        # change any object in the file. So we use file:append for
        # write_object:overwrite.
        mode = "w" if wo_mode == "of" else "a"

        file_kwargs = {
            k: h5py_kwargs[k]
            for k in h5py_kwargs & signature(h5py.File).parameters.keys()
        }

        result = _serializers._h5_write_lgdo(
            obj,
            name,
            self.gimme_file(
                lh5_file, mode=mode, page_buffer=page_buffer, **file_kwargs
            ),
            group=group,
            start_row=start_row,
            n_rows=n_rows,
            wo_mode=wo_mode,
            write_start=write_start,
            **h5py_kwargs,
        )
        self._set_modified(lh5_file, name, group)
        return result

    def write_view(
        self,
        target: str | h5py.Group | h5py.Dataset,
        entries: ArrayLike,
        name: str,
        lh5_file: str | Path | h5py.File,
        link_type: Literal["hard", "soft", "external"] | None = None,
        external_file: str | Path | None = None,
        group: str | h5py.Group = "/",
        start_row: int = 0,
        n_rows: int | None = None,
        wo_mode: str | None = None,
        write_start: int = 0,
        page_buffer: int = 0,
        **h5py_kwargs,
    ) -> None:
        """Write a view into an LH5 file.

        See Also
        --------
        .core.write_view
        """
        wo_mode = utils.normalize_womode(wo_mode)
        if wo_mode is None:
            wo_mode = self.default_mode
            if wo_mode == "r" or (
                wo_mode == "of"
                and self.base_path.joinpath(lh5_file) in self._file_cache
            ):
                wo_mode = "a"
        if wo_mode == "of":
            write_start = 0

        # If group/dataset has been modified, switch to append to allow further modifications
        if wo_mode == "w" and self._is_modified(lh5_file, name, group):
            wo_mode = "a"

        # "mode" is for the h5df.File and wo_mode is for this function
        # In hdf5, 'a' is really "modify" -- in addition to appending, you can
        # change any object in the file. So we use file:append for
        # write_object:overwrite.
        mode = "w" if wo_mode == "of" else "a"

        file_kwargs = {
            k: h5py_kwargs[k]
            for k in h5py_kwargs & signature(h5py.File).parameters.keys()
        }
        h5py_kwargs = {k: v for k, v in h5py_kwargs.items() if k not in file_kwargs}

        lh5_file = self.gimme_file(
            lh5_file, mode=mode, page_buffer=page_buffer, **file_kwargs
        )

        result = _serializers._h5_write_view(
            target,
            entries,
            name,
            lh5_file,
            link_type=link_type,
            external_file=external_file,
            group=group,
            start_row=start_row,
            n_rows=n_rows,
            wo_mode=wo_mode,
            write_start=write_start,
            **h5py_kwargs,
        )
        self._set_modified(lh5_file, name, group)
        return result

    def close(self, lh5_file: str | None = None) -> None:
        """Close a file in the store and remove from cache.

        If ``lh5_file`` is ``None``, close all files.
        """

        if lh5_file is None:
            for h5f, _ in self._file_cache.values():
                h5f.close()
            self._file_cache.clear()
        else:
            full_path = self.base_path.joinpath(lh5_file)
            if full_path in self._file_cache:
                self._file_cache[full_path][0].close()
                del self._file_cache[full_path]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False

    def read_n_rows(self, name: str, lh5_file: str | Path | h5py.File) -> int | None:
        """Look up the number of rows in an Array-like object called `name` in `lh5_file`.

        Return ``None`` if it is a :class:`.Scalar` or a :class:`.Struct`.
        """
        return utils.read_n_rows(name, self.gimme_file(lh5_file))

    def read_size_in_bytes(self, name: str, lh5_file: str | Path | h5py.File) -> int:
        """Look up the size (in bytes) of the object in memory. Will recursively
        crawl through all objects in a Struct or Table.
        """
        return utils.read_size_in_bytes(name, self.gimme_file(lh5_file))
