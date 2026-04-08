import asyncio
import logging
import tarfile
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


async def resolve_root_tex(tar_path: Path) -> Path | None:
    """
    Extract tar_path to a temporary directory and return the absolute
    path to the root .tex file, or None if no .tex file is found.

    Heuristics applied in this exact order — return on first match:

    1. A file named exactly "main.tex" at any depth in the archive.
       If multiple "main.tex" files exist, prefer the one at the
       shallowest directory depth (fewest path components).

    2. A .tex file containing the string "\\documentclass" anywhere
       in its content. If multiple match, prefer the one at the
       shallowest depth. Read each .tex file with errors="ignore"
       to handle non-UTF-8 content without raising.

    3. The .tex file with the greatest number of lines among all
       .tex files in the archive. Ties broken by shallowest depth.

    If the archive contains zero .tex files, return None.

    Extraction:
      Uses tarfile.open(tar_path, "r:gz") inside a with block.
      Extracts to a temporary directory created with tempfile.mkdtemp().
      Does not clean up the temp directory — the caller (parser in M1-T06)
      will read the extracted files and is responsible for cleanup.
      Returns the absolute Path to the resolved .tex file.

    Safety:
      Rejects archive members whose resolved extraction path escapes the
      temp directory (path traversal attack). For each member, checks:
        member_path = (Path(tmpdir) / member.name).resolve()
        if not str(member_path).startswith(tmpdir):
            skip the member and log a WARNING with the member name.
    """
    tmpdir = tempfile.mkdtemp()
    tmpdir_path = Path(tmpdir).resolve()

    with tarfile.open(tar_path, "r:gz") as tar:
        safe_members: list[tarfile.TarInfo] = []
        for member in tar.getmembers():
            member_path = (tmpdir_path / member.name).resolve()
            if not str(member_path).startswith(str(tmpdir_path)):
                logger.warning(
                    "Skipping path traversal attempt: member %s in %s",
                    member.name,
                    tar_path.name,
                )
                continue
            safe_members.append(member)

        tar.extractall(path=tmpdir_path, members=safe_members)

    tex_files = list(tmpdir_path.rglob("*.tex"))
    logger.info(
        "Resolving root .tex in %s: %d .tex files found",
        tar_path.name,
        len(tex_files),
    )

    if not tex_files:
        return None

    def depth(p: Path) -> int:
        return len(p.relative_to(tmpdir_path).parts)

    # Heuristic 1: file named exactly "main.tex", shallowest wins
    main_tex_files = [f for f in tex_files if f.name == "main.tex"]
    if main_tex_files:
        resolved = min(main_tex_files, key=depth)
        logger.info("Root resolved via heuristic 1: %s", resolved.name)
        return resolved.resolve()

    # Heuristic 2: file containing \documentclass, shallowest wins
    documentclass_files: list[Path] = []
    for tex_file in tex_files:
        try:
            content = tex_file.read_text(encoding="utf-8", errors="ignore")
            if "\\documentclass" in content:
                documentclass_files.append(tex_file)
        except OSError:
            pass

    if documentclass_files:
        resolved = min(documentclass_files, key=depth)
        logger.info("Root resolved via heuristic 2: %s", resolved.name)
        return resolved.resolve()

    # Heuristic 3: largest file by line count, ties broken by shallowest depth
    logger.warning(
        "Heuristic 3 used for %s — least reliable, flagged for review",
        tar_path.name,
    )

    def line_count(p: Path) -> int:
        try:
            return sum(1 for _ in p.open("r", encoding="utf-8", errors="ignore"))
        except OSError:
            return 0

    resolved = max(tex_files, key=lambda p: (line_count(p), -depth(p)))
    logger.info("Root resolved via heuristic 3: %s", resolved.name)
    return resolved.resolve()


def resolve_root_tex_sync(tar_path: Path) -> Path | None:
    """Synchronous wrapper around resolve_root_tex for non-async callers."""
    return asyncio.run(resolve_root_tex(tar_path))
