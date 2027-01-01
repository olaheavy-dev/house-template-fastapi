"""The folder the backend goes in: backend_dir in the base answers (default backend).

The code stays in template/backend. A link beside it, whose name renders to the chosen folder (or to
nothing for the default), makes Copier write the same files there, and _exclude drops the default one.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import copier
import pytest
import yaml
from copier.errors import TaskError

from conftest import ROOT, TEMPLATE
from test_golden_render import git
from test_update import copy_layer, tagged_repo, update  # noqa: F401 (a fixture)

FOLDER = "apps/orders"
ANSWERS = ".copier-answers.fastapi.yml"
OPTIONS = [
    {"database": database, "storage": storage, "llm": llm}
    for database, storage, llm in itertools.product([True, False], [True, False], ["none", "langchain", "maf"])
    if database or llm == "none"
]


def files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(root).parts
            and not p.name.startswith(".copier-answers")}


@pytest.mark.parametrize("options", OPTIONS, ids=lambda o: "-".join(str(v) for v in o.values()))
def test_a_chosen_folder_gets_the_same_files_as_the_default(project, tmp_path, options):
    """Every option's _exclude patterns must follow the folder, or a part left out would come back."""
    made = {}
    for name, base in (("default", {}), ("chosen", {"backend_dir": FOLDER})):
        dst = project(**base)
        copier.run_copy(str(ROOT), dst, data=options, defaults=True, unsafe=True, quiet=True, vcs_ref="HEAD")
        made[name] = files(dst)
        dst.rename(tmp_path / name)

    moved = {re.sub(r"^backend/", f"{FOLDER}/", path) for path in made["default"]}
    assert set(made["chosen"]) == moved
    for path, content in made["default"].items():
        if path.endswith(".py") or path.endswith("uv.lock"):  # code never depends on the folder's name
            assert made["chosen"][re.sub(r"^backend/", f"{FOLDER}/", path)] == content, path


def test_no_command_or_path_names_the_default_folder(render, project):
    dst = render(project(backend_dir=FOLDER))
    left = [path for path, content in files(dst).items() if not path.endswith((".py", ".lock"))
            and re.search(rb"(?<![\w./-])backend/|--directory backend\b|context: backend\b", content)]
    assert left == []


def test_the_link_is_the_only_one_and_points_at_the_backend():
    links = [p for p in TEMPLATE.iterdir() if p.is_symlink()]
    assert [p.name for p in links] == ["{% if backend_dir != 'backend' %}{{ backend_dir }}{% endif %}"]
    assert links[0].resolve() == (TEMPLATE / "backend").resolve()


def test_a_project_never_gets_a_link(render, project):
    assert not [p for p in render(project(backend_dir=FOLDER)).rglob("*") if p.is_symlink()]


def test_base_answers_without_the_question_mean_the_default(render):
    dst = render()
    assert (dst / "backend/pyproject.toml").is_file()
    assert yaml.safe_load((dst / ANSWERS).read_text())["backend_dir"] == "backend"


def test_a_folder_that_disagrees_with_the_base_is_refused(render, project):
    with pytest.raises(ValueError, match="backend_dir"):
        render(project(backend_dir=FOLDER), backend_dir="apps/other")


def test_an_update_keeps_to_the_folder_and_to_the_projects_own_edits(tagged_repo, project):
    for name in ("uv.lock", "src/app/health.py"):
        path = tagged_repo / "template/backend" / name
        path.write_text(path.read_text() + "# from v100.0.2\n")
    git(tagged_repo, "commit", "-q", "-am", "chore: v100.0.2")
    git(tagged_repo, "tag", "v100.0.2")
    dst = project(backend_dir=FOLDER)
    copy_layer(tagged_repo, dst, "v100.0.0")
    lock, main = dst / FOLDER / "uv.lock", dst / FOLDER / "src/app/main.py"
    lock.write_text("the project's own lock\n")
    main.write_text(main.read_text() + "# ours\n")
    git(dst, "init", "-q", "-b", "main")
    git(dst, "add", "-A")
    git(dst, "commit", "-q", "-m", "chore: start")

    update(dst, "v100.0.2")

    assert (dst / FOLDER / "src/app/health.py").read_text().endswith("# from v100.0.2\n")
    assert main.read_text().endswith("# ours\n")
    assert lock.read_text() == "the project's own lock\n"
    assert not (dst / "backend").exists()
    assert not list(dst.rglob("*.rej"))


def set_base_folder(dst: Path, folder: str) -> None:
    path = dst / ".copier-answers.base.yml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "backend_dir": folder}))


@pytest.fixture
def edited(tagged_repo, project) -> Path:  # noqa: F811
    """A project with the code in backend/ and its own edits, whose base answers now say FOLDER."""
    dst = project()
    copy_layer(tagged_repo, dst, "v100.0.0")
    for name in ("src/app/main.py", "uv.lock"):
        path = dst / "backend" / name
        path.write_text(path.read_text() + "# ours\n")
    git(dst, "init", "-q", "-b", "main")
    set_base_folder(dst, FOLDER)
    git(dst, "add", "-A")
    git(dst, "commit", "-q", "-m", "chore: start")
    return dst


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "older layer without the answer"])
def test_an_update_stops_while_the_code_is_in_the_old_folder(edited, capfd, recorded):
    if not recorded:
        path = edited / ANSWERS
        path.write_text(path.read_text().replace("backend_dir: backend\n", ""))
        git(edited, "commit", "-q", "-am", "chore: older answers")
    before = files(edited)

    with pytest.raises(TaskError):
        update(edited, "v100.0.1")

    assert f"mkdir -p apps && git mv backend {FOLDER}" in capfd.readouterr().err
    assert files(edited) == before


def test_after_git_mv_the_update_keeps_every_edit(edited):
    (edited / "apps").mkdir()
    git(edited, "mv", "backend", FOLDER)
    git(edited, "commit", "-q", "-m", "chore: move")

    update(edited, "v100.0.1")

    for name in ("src/app/main.py", "uv.lock"):  # perhaps between conflict markers: never lost
        assert "# ours\n" in (edited / FOLDER / name).read_text(), name
    assert not (edited / "backend").exists()
    assert yaml.safe_load((edited / ANSWERS).read_text())["backend_dir"] == FOLDER
