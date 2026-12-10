"""Hostile archives: the limits apply before any file is read and no code is ever run."""

import io
import zipfile

from scinr.newton import ArchiveLimits, translate_python_bundle_zip

CATALOG = 'THEME_DESCRIPTION = "x"\nSELECTABLE_MODELS = []\n'


def make_zip(entries, compression=zipfile.ZIP_STORED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for entry in entries:
            if isinstance(entry, zipfile.ZipInfo):
                archive.writestr(entry, "x = 1\n")
            else:
                name, content = entry
                archive.writestr(name, content)
    return buffer.getvalue()


def codes(result):
    return [i.code for i in result.issues]


def test_parent_path_rejected():
    result = translate_python_bundle_zip(
        make_zip([("pkg/catalog.py", CATALOG), ("../evil.py", "")])
    )
    assert "unsafe_path" in codes(result) and result.bundle is None


def test_absolute_path_rejected():
    result = translate_python_bundle_zip(make_zip([("/abs.py", ""), ("pkg/catalog.py", CATALOG)]))
    assert "unsafe_path" in codes(result) and result.bundle is None


def test_backslash_rejected():
    result = translate_python_bundle_zip(make_zip([("a\\b.py", ""), ("pkg/catalog.py", CATALOG)]))
    assert "unsafe_path" in codes(result) and result.bundle is None


def test_symlink_rejected():
    link = zipfile.ZipInfo("pkg/link.py")
    link.external_attr = 0o120777 << 16
    result = translate_python_bundle_zip(make_zip([("pkg/catalog.py", CATALOG), link]))
    assert "unsafe_path" in codes(result) and result.bundle is None


def test_too_many_files():
    entries = [(f"pkg/m{i}.py", "") for i in range(4)]
    result = translate_python_bundle_zip(make_zip(entries), limits=ArchiveLimits(max_files=3))
    assert codes(result) == ["limits_exceeded"]


def test_too_large():
    entries = [("pkg/catalog.py", CATALOG), ("pkg/m.py", "x = '" + "a" * 2000 + "'")]
    result = translate_python_bundle_zip(make_zip(entries), limits=ArchiveLimits(max_bytes=1000))
    assert codes(result) == ["limits_exceeded"]


def test_zip_bomb_ratio():
    data = make_zip(
        [("pkg/catalog.py", CATALOG), ("pkg/big.py", "#" * 200_000)], zipfile.ZIP_DEFLATED
    )
    result = translate_python_bundle_zip(data)
    assert codes(result) == ["limits_exceeded"]
    assert "compression ratio" in result.issues[0].message


def test_not_a_zip_and_bad_encoding():
    assert codes(translate_python_bundle_zip(b"hello")) == ["invalid_zip"]
    result = translate_python_bundle_zip(
        make_zip([("pkg/catalog.py", CATALOG), ("pkg/bad.py", b"\xff\xfe")])
    )
    assert "invalid_encoding" in codes(result)


def test_ignored_entries():
    data = make_zip(
        [
            ("pkg/catalog.py", CATALOG),
            ("__MACOSX/x", "junk"),
            ("pkg/__pycache__/m.cpython-314.pyc", b"\x00"),
            (".DS_Store", b"\x00"),
        ]
    )
    assert translate_python_bundle_zip(data).issues == []
    nested = make_zip([("pkg/catalog.py", CATALOG), ("pkg/inner.zip", b"PK")])
    assert codes(translate_python_bundle_zip(nested)) == ["ignored_file"]


def test_code_is_never_run(tmp_path):
    marker = tmp_path / "ran"
    evil = f"open({str(marker)!r}, 'w').write('x')\nraise SystemExit(1)\n"
    data = make_zip([("pkg/catalog.py", CATALOG), ("pkg/models.py", evil)])
    result = translate_python_bundle_zip(data)
    assert result.bundle is not None
    assert not marker.exists()


def test_too_many_themes():
    entries = [(f"pkg/t{i}/catalog.py", CATALOG) for i in range(3)]
    result = translate_python_bundle_zip(make_zip(entries), limits=ArchiveLimits(max_themes=2))
    assert "limits_exceeded" in codes(result) and result.bundle is None
