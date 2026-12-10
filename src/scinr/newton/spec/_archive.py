"""
Safe reading of a zip of Python files (the upload of a bundle).

The archive is checked **before** any content is read: number of entries, paths, links, the
declared size and the compression ratio. Then the bytes are read counting the real size, so a
lying header cannot get past the limit. Nothing here imports or runs the files.
"""

import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from scinr.newton.spec.translate import _common_folder
from scinr.newton.spec.validation import SpecIssue

_RATIO_MIN_BYTES = 100_000


@dataclass(frozen=True)
class ArchiveLimits:
    """Technical limits of the archive of a bundle."""

    max_bytes: int = 25_000_000  # sum of the .py files read, unpacked
    max_files: int = 2_000  # file entries (directories do not count)
    max_ratio: int = 100  # unpacked/compressed size of one entry, checked above 100_000 bytes
    max_path_chars: int = 255
    max_themes: int = 200


@dataclass(frozen=True)
class ArchiveContent:
    """The Python files of an archive, relative to its common folder."""

    files: dict[str, str]  # path relative to the package root -> text (.py only)
    root: str  # common folder ("" when there is none)
    issues: list[SpecIssue]


def _issue(code: str, message: str, severity: str = "error", where: str = "<zip>:1") -> SpecIssue:
    return SpecIssue(code, severity, message, where)  # type: ignore[arg-type]


def _ignored_silently(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return (
        "__MACOSX" in parts
        or "__pycache__" in parts
        or parts[-1] == ".DS_Store"
        or name.endswith(".pyc")
    )


def read_python_archive(data: bytes, limits: ArchiveLimits) -> ArchiveContent:
    """Read the ``.py`` files of a zip; ``issues`` holds every problem and warning."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return ArchiveContent(
            {}, "", [_issue("invalid_zip", "The file is not a valid zip archive.")]
        )
    infos = [
        i
        for i in archive.infolist()
        if not i.is_dir() and not i.filename.endswith("/") and not _ignored_silently(i.filename)
    ]
    if any(i.flag_bits & 0x1 for i in infos):
        return ArchiveContent(
            {}, "", [_issue("invalid_zip", "Encrypted archives are not supported.")]
        )
    if len(infos) > limits.max_files:
        return ArchiveContent(
            {},
            "",
            [
                _issue(
                    "limits_exceeded",
                    f"The archive has {len(infos)} files; the limit is {limits.max_files}.",
                )
            ],
        )
    unsafe: list[SpecIssue] = []
    for info in infos:
        name = info.filename
        path = PurePosixPath(name)
        reason = None
        if path.is_absolute() or name.startswith("/"):
            reason = "absolute paths are not allowed"
        elif ".." in path.parts:
            reason = "'..' is not allowed"
        elif "\\" in name or "\x00" in name:
            reason = "backslashes and null characters are not allowed"
        elif len(name) > limits.max_path_chars:
            reason = f"paths are limited to {limits.max_path_chars} characters"
        elif (info.external_attr >> 16) & 0o170000 == 0o120000:
            reason = "symbolic links are not allowed"
        if reason:
            shown = name.replace("\x00", "?")[:80]
            unsafe.append(
                _issue(
                    "unsafe_path", f"{shown!r} is not a safe path: {reason}.", where=f"{shown}:1"
                )
            )
    if unsafe:
        return ArchiveContent({}, "", unsafe)
    python = [i for i in infos if PurePosixPath(i.filename).suffix == ".py"]
    if sum(i.file_size for i in python) > limits.max_bytes:
        return ArchiveContent(
            {},
            "",
            [
                _issue(
                    "limits_exceeded",
                    f"The Python files are larger than {limits.max_bytes} bytes once unpacked.",
                )
            ],
        )
    for info in infos:
        if info.file_size > _RATIO_MIN_BYTES and (
            info.file_size / max(info.compress_size, 1) > limits.max_ratio
        ):
            return ArchiveContent(
                {},
                "",
                [
                    _issue(
                        "limits_exceeded",
                        f"{info.filename} has a compression ratio above {limits.max_ratio}.",
                    )
                ],
            )

    root = _common_folder([i.filename for i in infos])
    issues: list[SpecIssue] = []
    files: dict[str, str] = {}
    remaining = limits.max_bytes
    for info in sorted(infos, key=lambda i: i.filename):
        name = info.filename[len(root) + 1 :] if root else info.filename
        if PurePosixPath(info.filename).suffix != ".py":
            issues.append(
                _issue(
                    "ignored_file",
                    f"{name} is not a Python file and is ignored.",
                    "warning",
                    f"{name}:1",
                )
            )
            continue
        with archive.open(info) as handle:
            raw = handle.read(remaining + 1)
        remaining -= len(raw)
        if remaining < 0:
            return ArchiveContent(
                {},
                "",
                [
                    _issue(
                        "limits_exceeded",
                        f"The Python files are larger than {limits.max_bytes} bytes once unpacked.",
                    )
                ],
            )
        try:
            files[name] = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            issues.append(
                _issue("invalid_encoding", f"{name} is not UTF-8 text.", where=f"{name}:1")
            )
    return ArchiveContent(files, root, issues)
