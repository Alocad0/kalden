# Kalden core

The `kalden.core` namespace groups shared filesystem utilities and
domain-specific modules. Import the functions and classes you need directly
from their modules.

| Module | Documentation |
| --- | --- |
| `datascience` | [Data science and time series](datascience/README.md) |
| `mike` | [MIKE and MIKE+ workflows](mike/README.md) |
| `spatial` | [GIS, CAD and maps](spatial/README.md) |
| [`io.py`](io.py) | Generic filesystem operations (below) |

## Filesystem helpers

These helpers accept paths as strings or `pathlib.Path` objects. See the source
for exact signatures and exceptions.

| Function | Purpose |
| --- | --- |
| `ensure_dir_exists(path)` | Create a directory when needed. |
| `ensure_file_dir_exists(path)` | Create the parent directory of a file path. |
| `file_exists(path)` | Test whether a path points to a file. |
| `file_has_content(path)` | Test whether a file exists and has nonzero size. |
| `detect_file_encoding(path)` | Estimate a text file's encoding, or return `None`. |
| `is_dir_empty(path)` | Check whether a directory is empty. |
| `empty_dir(path, missing_ok=False)` | Remove a directory's contents while preserving the directory itself. |
| `create_temp_dir(prefix="tmp_", base_dir=None)` | Create a temporary directory. |
| `delete_temp_dir(path, ignore_errors=False)` | Delete a temporary directory and its contents. |
| `hello(name)` | Lightweight installation smoke test. |

```python
from kalden.core.io import (
    ensure_file_dir_exists, create_temp_dir, delete_temp_dir, file_has_content,
)

ensure_file_dir_exists("output/report.csv")
print(file_has_content("output/report.csv"))

work_dir = create_temp_dir(prefix="kalden_")
try:
    # Run a temporary-file workflow here.
    print(work_dir)
finally:
    delete_temp_dir(work_dir)
```

**Safety:** `empty_dir()` and `delete_temp_dir()` are destructive. Use them only
on explicitly selected scratch directories, not on model or source-data folders.
Encoding detection is heuristic; verify the result when reading important files.

[Back to Kalden](../../../README.md)
