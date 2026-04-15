import io
import tarfile
from pathlib import Path

import pytest

from src.parsing.root_resolver import resolve_root_tex_sync


def make_tar(tmp_path: Path, files: dict[str, str]) -> Path:
    """
    files: {archive_member_name: file_content_string}
    Returns path to a .tar.gz written to tmp_path.
    """
    tar_path = tmp_path / "test.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for name, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return tar_path


class TestRootResolver:
    def test_resolves_main_tex_by_name(self, tmp_path: Path) -> None:
        tar_path = make_tar(tmp_path, {
            "main.tex": "",
            "other.tex": "",
        })
        result = resolve_root_tex_sync(tar_path)
        assert result is not None
        assert result.name == "main.tex"

    def test_prefers_shallower_main_tex(self, tmp_path: Path) -> None:
        tar_path = make_tar(tmp_path, {
            "subdir/main.tex": "content",
            "main.tex": "content",
        })
        result = resolve_root_tex_sync(tar_path)
        assert result is not None
        assert result.name == "main.tex"
        # The shallower one should have fewer path components
        # (i.e., it should NOT be inside "subdir")
        assert "subdir" not in str(result)

    def test_resolves_by_documentclass_when_no_main_tex(self, tmp_path: Path) -> None:
        tar_path = make_tar(tmp_path, {
            "paper.tex": "\\documentclass{article}\n\\begin{document}\n",
            "macros.tex": "\\newcommand{\\foo}{bar}\n",
        })
        result = resolve_root_tex_sync(tar_path)
        assert result is not None
        assert result.name == "paper.tex"

    def test_resolves_by_largest_file_as_fallback(self, tmp_path: Path) -> None:
        tar_path = make_tar(tmp_path, {
            "short.tex": "hello\n",
            "long.tex": "x\n" * 100,
        })
        result = resolve_root_tex_sync(tar_path)
        assert result is not None
        assert result.name == "long.tex"

    def test_returns_none_for_archive_with_no_tex_files(self, tmp_path: Path) -> None:
        tar_path = make_tar(tmp_path, {
            "README.md": "# Readme\n",
            "figures/fig1.pdf": "fake pdf content",
        })
        result = resolve_root_tex_sync(tar_path)
        assert result is None

    def test_rejects_path_traversal_members(self, tmp_path: Path) -> None:
        tar_path = tmp_path / "traversal.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            # Malicious member with path traversal
            evil_data = b"malicious content"
            evil_info = tarfile.TarInfo(name="../../etc/passwd")
            evil_info.size = len(evil_data)
            tar.addfile(evil_info, io.BytesIO(evil_data))

            # Legitimate member
            good_data = b""
            good_info = tarfile.TarInfo(name="main.tex")
            good_info.size = len(good_data)
            tar.addfile(good_info, io.BytesIO(good_data))

        result = resolve_root_tex_sync(tar_path)
        assert result is not None
        assert result.name == "main.tex"
