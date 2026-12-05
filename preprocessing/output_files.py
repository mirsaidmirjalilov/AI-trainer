"""Publish one run's related files together, with rollback on normal filesystem errors."""

from pathlib import Path
from tempfile import mkdtemp


def publish_outputs(staging, out, names):
    staging, out = Path(staging), Path(out)
    for name in names:
        target = out / name
        if not (staging / name).is_file():
            raise FileNotFoundError(staging / name)
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Expected a regular output file: {target}")
    backup = Path(mkdtemp(prefix=".previous-run-", dir=out))
    saved, installed = [], []
    try:
        for name in names:
            target = out / name
            if target.exists():
                target.replace(backup / name)
                saved.append(name)
        for name in names:
            (staging / name).replace(out / name)
            installed.append(name)
    except OSError:
        try:
            for name in installed:
                if name not in saved:
                    (out / name).unlink()
            for name in saved:
                (backup / name).replace(out / name)
        except OSError as rollback_error:
            raise OSError(f"Could not restore every output. Recovery files: {backup}") from rollback_error
        backup.rmdir()
        raise
    for name in saved:
        (backup / name).unlink()
    backup.rmdir()
