from __future__ import annotations

from pathlib import Path


def find_project_root(start: str | Path | None = None) -> Path:
    """Locate the project root without depending on the shell working directory."""

    starts: list[Path] = []
    if start is not None:
        starts.append(Path(start).resolve())
    starts.append(Path(__file__).resolve())
    starts.append(Path.cwd().resolve())

    seen: set[Path] = set()
    for start_path in starts:
        base = start_path if start_path.is_dir() else start_path.parent
        for candidate in [base, *base.parents]:
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / "AGENTS.md").exists() and (candidate / "src").is_dir():
                return candidate

    raise FileNotFoundError("Cannot locate project root containing AGENTS.md and src/")


PROJECT_ROOT = find_project_root()


def project_path(*parts: str | Path) -> Path:
    """Build a project-root-relative path."""

    return PROJECT_ROOT.joinpath(*parts)


def display_path(path: str | Path, root: str | Path | None = None) -> str:
    """Return a readable relative path when possible, otherwise an absolute path."""

    path = Path(path).resolve()
    root_path = Path(root).resolve() if root is not None else PROJECT_ROOT
    try:
        return str(path.relative_to(root_path))
    except ValueError:
        return str(path)
