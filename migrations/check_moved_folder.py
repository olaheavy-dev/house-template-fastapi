"""Before an update: stop if the base answers name another folder and the code has not moved there.

Copier would write this layer's files in the new folder and delete them from the old one, edits
included, without a conflict. Stopping here, before anything is written, leaves the project as it is.
Copier migrations: https://copier.readthedocs.io/en/stable/configuring/#migrations
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml  # Copier depends on PyYAML, and this runs with Copier's own Python.


def answer(file: str, key: str, default: str) -> str:
    path = Path(file)
    answers = yaml.safe_load(path.read_text()) if path.is_file() else None
    return str((answers or {}).get(key, default))


def main(answers_file: str) -> int:
    old = answer(answers_file, "backend_dir", "backend")
    new = answer(".copier-answers.base.yml", "backend_dir", "backend")
    if old == new or not (Path(old) / "pyproject.toml").is_file():
        return 0
    parent = Path(new).parent.as_posix()
    make_parent = "" if parent == "." else f"mkdir -p {parent} && "
    print(f"Stopped, and nothing was changed: the base answers put this layer in {new}/, but its code is "
          f"still in {old}/, and this update would delete your edits there. Move it first, then update "
          f"again:\n  {make_parent}git mv {old} {new} && git commit -m \"chore: move {old} to {new}\"\n"
          f"If {new}/ already has the code, delete {old}/ instead.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
