#!/usr/bin/env python3
"""Release helper for oceanstream (oceanstream-cli) and oceanstream-echopype (echopype fork).

The same file is in both repositories as scripts/release.py; keep the two copies identical.
It works out which project it is in from the name in pyproject.toml.

    python3 scripts/release.py status    # what is released, what is waiting, what to run next
    python3 scripts/release.py prepare   # new version: release commit and tag, local only
    python3 scripts/release.py publish   # build from the tag, push branch and tag, upload to PyPI

Every value is asked for, with its default in brackets: press Enter to take it. Questions that
push or upload default to No. Nothing leaves the machine before `publish`, and `publish`
builds and checks the package before it pushes anything.

Release order when oceanstream needs a new fork version: publish oceanstream-echopype first.
oceanstream's push to main builds the GHCR images, which install the pinned fork from PyPI.

Standard library only, Python 3.9 or later. build and twine come from the running Python if
it has them, otherwise from a venv this script creates (RELEASE_VENV, default
~/.cache/oceanstream-release/venv). RELEASE_PYTHON names a Python that has both.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "release-script"


@dataclass(frozen=True)
class Project:
    dist: str  # name on PyPI
    branch: str  # branch releases are cut from
    tag_message: str  # annotated tag message, {version} filled in
    version_from_tag: bool  # setuptools_scm (fork) or a static version in pyproject (oceanstream)
    version_files: tuple[str, ...] = ()  # files whose copies of the version follow a release
    changelog: str | None = None
    commit_message: str = "build(release): {version}"
    pin_dist: str | None = None  # dependency pinned with == in pyproject.toml
    pin_repo: str | None = None  # git repository holding the pinned dependency's tags
    hpc_requirements: str | None = None  # file pinning that dependency by git commit
    images_workflow: str | None = None  # GitHub workflow a push to the branch starts
    status_doc: str | None = None  # file worth updating before a release (fork)
    bump_final_to: str = ""  # "a": after a final X.Y.Z, suggest X.Y.(Z+1)a1 (fork)
    push_note: str = ""
    after_publish: tuple[str, ...] = field(default_factory=tuple)


PROJECTS = {
    "oceanstream": Project(
        dist="oceanstream",
        branch="main",
        tag_message="oceanstream {version}",
        version_from_tag=False,
        version_files=(
            "pyproject.toml",
            "oceanstream/README.md",
            "skills.md",
            ".github/skills/oceanstream/skills.md",
        ),
        changelog="CHANGELOG.md",
        pin_dist="oceanstream-echopype",
        pin_repo="https://github.com/OceanStreamIO/echopype.git",
        hpc_requirements="requirements-hpc.txt",
        images_workflow="images.yml",
        push_note=(
            "Pushing main runs the 'Docker images' workflow (images.yml) when the push touches the "
            "image sources, and it publishes new GHCR images. Deployments pin exact image tags, "
            "so nothing is redeployed."
        ),
        after_publish=(
            "Images: the 'Docker images' run for the tag commit publishes ghcr.io images tagged "
            "sha-<commit>; `make release-status` shows how it went.",
        ),
    ),
    "oceanstream-echopype": Project(
        dist="oceanstream-echopype",
        branch="oceanstream-integration",
        tag_message="oceanstream-echopype {version}",
        version_from_tag=True,
        status_doc="UPSTREAM_STATUS.md",
        bump_final_to="a",
        commit_message="docs(fork): UPSTREAM_STATUS for {version}",
        push_note=(
            "Pushing the tag publishes nothing by itself: the fork's pypi.yaml uploads only from "
            "echostack-org/echopype, so the upload below is the release."
        ),
        after_publish=(
            "oceanstream: run `make release-prepare` in oceanstream-cli and give this version "
            "as the oceanstream-echopype pin.",
        ),
    ),
}

VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?(?:\.post(\d+))?$")
HTTP_NOT_FOUND = 404
SHOW = 20  # list at most this many commits or files
DRAFT_MARK = "<!-- release draft: rewrite this section for users, then delete this line -->"


class Failure(Exception):
    """A check failed; the message says what to do."""


# --------------------------------------------------------------------------- small helpers


def run(args: list[str], *, cwd: Path | None = None, check: bool = True, capture: bool = True,
        env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(args, cwd=cwd or ROOT, text=True, capture_output=capture, env=env,
                          check=False)
    if check and proc.returncode != 0:
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip() if capture else ""
        raise Failure(f"`{' '.join(args)}` failed with exit code {proc.returncode}"
                      + (f":\n{detail}" if detail else ""))
    return (proc.stdout or "").strip() if capture else ""


def git(*args: str, check: bool = True) -> str:
    return run(["git", *args], check=check)


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          check=False).returncode == 0


def ask(question: str, default: str = "", check=None) -> str:
    while True:
        suffix = f" [{default}]" if default else ""
        try:
            answer = input(f"{question}{suffix}: ").strip()
        except EOFError:
            raise Failure("no answer: input closed") from None
        value = answer or default
        problem = check(value) if check else None
        if problem:
            print(f"  {problem}")
            continue
        return value


def confirm(question: str, default: bool) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        try:
            answer = input(f"{question} [{hint}]: ").strip().lower()
        except EOFError:
            raise Failure("no answer: input closed") from None
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  answer y or n")


def pause(text: str) -> None:
    try:
        input(text)
    except EOFError:
        raise Failure("no answer: input closed") from None


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def row(label: str, text: str) -> None:
    print(f"{label:<14} {text}")


def short(sha: str | None) -> str:
    return sha[:8] if sha else "-"


def version_tag(version: str) -> str:
    return f"v{version}"


# --------------------------------------------------------------------------- versions


def version_key(version: str) -> tuple[int, ...] | None:
    m = VERSION_RE.match(version)
    if not m:
        return None
    major, minor, patch, pre, pre_n, post = m.groups()
    rank = {"a": 0, "b": 1, "rc": 2, None: 3}[pre]
    return (int(major), int(minor), int(patch), rank, int(pre_n or 0), int(post or 0))


def bump(version: str, final_to: str = "") -> str:
    m = VERSION_RE.match(version)
    if not m:
        return ""
    major, minor, patch, pre, pre_n, _ = m.groups()
    if pre:
        return f"{major}.{minor}.{patch}{pre}{int(pre_n) + 1}"
    return f"{major}.{minor}.{int(patch) + 1}" + (f"{final_to}1" if final_to else "")


def is_prerelease(version: str) -> bool:
    m = VERSION_RE.match(version)
    return bool(m and m.group(4))


def version_pattern(version: str) -> re.Pattern[str]:
    return re.compile(r"(?<![0-9A-Za-z.])" + re.escape(version) + r"(?![0-9A-Za-z])")


# --------------------------------------------------------------------------- project files


def detect_project() -> Project:
    pyproject = ROOT / "pyproject.toml"
    if not pyproject.exists():
        raise Failure(f"no pyproject.toml in {ROOT}")
    m = re.search(r'^name\s*=\s*"([^"]+)"', pyproject.read_text(), re.M)
    if not m or m.group(1) not in PROJECTS:
        raise Failure(f"{pyproject} names no project this script knows ({', '.join(PROJECTS)})")
    return PROJECTS[m.group(1)]


def pyproject_version(text: str) -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise Failure("pyproject.toml has no `version = \"...\"` line")
    return m.group(1)


def pin_of(p: Project, text: str) -> str | None:
    if not p.pin_dist:
        return None
    m = re.search(rf'^{re.escape(p.pin_dist)}\s*=\s*\{{\s*version\s*=\s*"==([^"]+)"', text, re.M)
    return m.group(1) if m else None


def hpc_pin_of(p: Project) -> str | None:
    if not p.hpc_requirements:
        return None
    path = ROOT / p.hpc_requirements
    m = re.search(rf"^{re.escape(p.pin_dist or '')} @ git\+\S+@([0-9a-f]{{7,40}})\s*$",
                  path.read_text(), re.M) if path.exists() else None
    return m.group(1) if m else None


# --------------------------------------------------------------------------- git state


def current_branch() -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD")


def dirty_files() -> list[str]:
    """Tracked files with staged or unstaged changes."""
    return git("diff", "--name-only", "HEAD").splitlines()


def head() -> str:
    return git("rev-parse", "HEAD")


def release_tags() -> list[str]:
    tags = [t for t in git("tag", "--list", "v*").split() if version_key(t[1:])]
    return sorted(tags, key=lambda t: version_key(t[1:]))


def last_tag_before_head() -> str | None:
    """Newest release tag that HEAD contains."""
    reachable = [t for t in release_tags() if git_ok("merge-base", "--is-ancestor", t, "HEAD")]
    return reachable[-1] if reachable else None


def tag_at_head() -> str | None:
    tags = [t for t in git("tag", "--points-at", "HEAD").split() if version_key(t[1:])]
    return sorted(tags, key=lambda t: version_key(t[1:]))[-1] if tags else None


def commit_of(ref: str) -> str | None:
    out = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                         cwd=ROOT, capture_output=True, text=True, check=False)
    return out.stdout.strip() or None


def commits_between(base: str | None, tip: str = "HEAD") -> list[str]:
    spec = f"{base}..{tip}" if base else tip
    out = git("log", "--no-merges", "--format=%h %s", spec)
    return out.splitlines() if out else []


def fetch_origin(required: bool) -> bool:
    proc = subprocess.run(["git", "fetch", "--quiet", "origin"], cwd=ROOT,
                          capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return True
    message = f"`git fetch origin` failed: {proc.stderr.strip()}"
    if required:
        raise Failure(message)
    print(f"warning: {message}; origin state below is from the last fetch")
    return False


def ahead_behind(branch: str) -> tuple[int, int] | None:
    if not commit_of(f"origin/{branch}") or not commit_of(branch):
        return None
    out = git("rev-list", "--left-right", "--count", f"{branch}...origin/{branch}")
    ahead, behind = out.split()
    return int(ahead), int(behind)


def remote_refs(url: str = "origin", *patterns: str) -> dict[str, str]:
    """Ref name -> commit on a remote; annotated tags resolve to their commit."""
    # An exact tag name matches only the tag object; ask for the peeled entry too.
    peeled = [f"{pat}^{{}}" for pat in patterns if pat.startswith("refs/tags/") and "*" not in pat]
    out = run(["git", "ls-remote", url, *patterns, *peeled])
    refs: dict[str, str] = {}
    for line in out.splitlines():
        sha, ref = line.split("\t")
        if ref.endswith("^{}"):
            refs[ref[:-3]] = sha
        else:
            refs.setdefault(ref, sha)
    return refs


def github_slug() -> str | None:
    url = git("remote", "get-url", "origin", check=False)
    m = re.search(r"github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?/?$", url)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- PyPI and GitHub


def get_json(url: str):
    """Parsed JSON, {} for a 404, None when the service can't be reached."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        return {} if exc.code == HTTP_NOT_FOUND else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def pypi_base(repository: str = "pypi") -> str:
    return "https://test.pypi.org" if repository == "testpypi" else "https://pypi.org"


def pypi_versions(dist: str) -> list[str] | None:
    data = get_json(f"{pypi_base()}/pypi/{dist}/json")
    if data is None:
        return None
    versions = [v for v, files in (data.get("releases") or {}).items() if files and version_key(v)]
    return sorted(versions, key=version_key)


def pypi_has(dist: str, version: str, repository: str = "pypi") -> bool | None:
    data = get_json(f"{pypi_base(repository)}/pypi/{dist}/{version}/json")
    if data is None:
        return None
    return bool(data.get("urls"))


def pypi_upload_time(dist: str, version: str) -> str:
    data = get_json(f"{pypi_base()}/pypi/{dist}/{version}/json") or {}
    times = sorted(u.get("upload_time_iso_8601", "") for u in data.get("urls") or [])
    return times[0][:16].replace("T", " ") + " UTC" if times else ""


def workflow_runs(workflow: str, sha: str) -> list[dict] | None:
    slug = github_slug()
    if not slug:
        return None
    data = get_json(f"https://api.github.com/repos/{slug}/actions/workflows/{workflow}/runs"
                    f"?head_sha={sha}&per_page=5")
    if data is None:
        return None
    return data.get("workflow_runs") or []


# --------------------------------------------------------------------------- build and checks


def tool_python() -> str:
    """A Python with build and twine, creating the release venv if needed."""
    probe = "import build, twine"
    explicit = os.environ.get("RELEASE_PYTHON")
    candidates = [explicit] if explicit else [sys.executable]
    venv = Path(os.environ.get("RELEASE_VENV", Path.home() / ".cache/oceanstream-release/venv"))
    venv_python = venv / "bin" / "python"
    candidates.append(str(venv_python))
    for python in candidates:
        if python and Path(python).exists() and subprocess.run(
                [python, "-c", probe], capture_output=True, check=False).returncode == 0:
            return python
    if explicit:
        raise Failure(f"RELEASE_PYTHON={explicit} has no build or twine")
    if not confirm(f"build and twine aren't installed. Create a venv for them at {venv}?", True):
        raise Failure("stopped: no build/twine. Set RELEASE_PYTHON to a Python that has both.")
    run([sys.executable, "-m", "venv", str(venv)], capture=False)
    run([str(venv_python), "-m", "pip", "install", "--quiet", "--upgrade", "pip", "build", "twine"],
        capture=False)
    return str(venv_python)


def copy_worktree(dest: Path) -> None:
    """Tracked files as they are on disk now, without .git."""
    names = git("ls-files", "-z").split("\0")
    for name in filter(None, names):
        src = ROOT / name
        if src.is_dir() or (not src.exists() and not src.is_symlink()):
            continue  # submodule, or deleted
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target, follow_symlinks=False)


def build(p: Project, version: str, source: str, outdir: Path) -> list[Path]:
    """Build sdist and wheel into an empty `outdir`.

    source: "worktree" (tracked files as they are on disk, before a commit), "head" (a clean
    clone of the current branch, the version given to setuptools_scm) or a tag (a clean clone
    of the tag: what gets uploaded).
    """
    python = tool_python()
    with tempfile.TemporaryDirectory(prefix="release-src-") as tmp:
        src = Path(tmp) / "src"
        env = dict(os.environ)
        if source == "worktree":
            print(f"Building {p.dist} {version} from the tracked files in the working tree ...")
            src.mkdir()
            copy_worktree(src)
        elif source == "head":
            branch = current_branch()
            if branch == "HEAD":
                raise Failure("HEAD is detached: check out a branch first")
            print(f"Building {p.dist} {version} from a clean clone of {branch} ...")
            run(["git", "clone", "--quiet", "--depth", "1", "--branch", branch,
                 ROOT.as_uri(), str(src)])
            if run(["git", "rev-parse", "HEAD"], cwd=src) != head():
                raise Failure("the clone isn't at HEAD; run the step again")
        else:
            print(f"Building {p.dist} {version} from a clean clone of {source} ...")
            run(["git", "clone", "--quiet", "--depth", "1", "--branch", source,
                 ROOT.as_uri(), str(src)])
        if p.version_from_tag and source != version_tag(version):
            env["SETUPTOOLS_SCM_PRETEND_VERSION"] = version
        proc = subprocess.run([python, "-m", "build", "--outdir", str(outdir), str(src)],
                              text=True, capture_output=True, env=env, check=False)
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])
            raise Failure(f"the build failed:\n{tail}")
    files = sorted(outdir.glob("*.whl")) + sorted(outdir.glob("*.tar.gz"))
    run([python, "-m", "twine", "check", *map(str, files)])
    check_metadata(p, version, files)
    for f in files:
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
    print("  twine check passed; the wheel's metadata names the right version"
          + (" and pin" if p.pin_dist else ""))
    return files


def check_metadata(p: Project, version: str, files: list[Path]) -> None:
    wheels = [f for f in files if f.suffix == ".whl"]
    sdists = [f for f in files if f.name.endswith(".tar.gz")]
    if len(wheels) != 1 or len(sdists) != 1:
        raise Failure(f"expected one wheel and one sdist, got {[f.name for f in files]}")
    with zipfile.ZipFile(wheels[0]) as wheel:
        name = next(n for n in wheel.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = wheel.read(name).decode()
    m = re.search(r"^Version: (.+)$", metadata, re.M)
    built = m.group(1).strip() if m else "?"
    if built != version:
        raise Failure(f"the wheel says version {built}, not {version}: don't upload it")
    if p.pin_dist:
        pin = re.search(rf"^Requires-Dist: {re.escape(p.pin_dist)}\s*\(?==([^);\s]+)", metadata,
                        re.M)
        print(f"  wheel requires {p.pin_dist}=={pin.group(1) if pin else '(not pinned!)'}")


# --------------------------------------------------------------------------- editor


def edit_file(path: Path, what: str) -> None:
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    if editor and confirm(f"Open {what} in `{editor}`?", True):
        subprocess.run([*shlex.split(editor), str(path)], check=False)
    else:
        pause(f"Edit {path} now, save it, then press Enter to go on: ")


def edit_until_written(path: Path, marker: str) -> None:
    """Open the file, then keep asking while the draft marker line is still in it."""
    edit_file(path, path.name)
    while marker in path.read_text():
        choice = ask(f"{path.name} still has the draft line. Enter = check again once it's "
                     "saved, k = keep the draft as it is, a = abort", "",
                     lambda v: None if v in ("", "k", "a") else "answer Enter, k or a")
        if choice == "k":
            return
        if choice == "a":
            raise Failure(f"stopped. {path.name} keeps your edits; run the step again to go on.")


# --------------------------------------------------------------------------- status


def list_lines(lines: list[str], indent: str, limit: int = SHOW) -> None:
    for line in lines[:limit]:
        print(f"{indent}{line}")
    if len(lines) > limit:
        print(f"{indent}... and {len(lines) - limit} more")


def status_branch(p: Project) -> None:
    branch = current_branch()
    dirty = dirty_files()
    row("Repository", f"{ROOT}  (origin {github_slug() or git('remote', 'get-url', 'origin')})")
    state = f"{len(dirty)} changed files" if dirty else "clean"
    ab = ahead_behind(branch)
    sync = ("not on origin" if ab is None else "level with origin" if ab == (0, 0)
            else f"{ab[0]} ahead, {ab[1]} behind origin/{branch}")
    note = "" if branch == p.branch else f"  (releases come from {p.branch})"
    row("Branch", f"{branch}, {state}, {sync}{note}")


def status_tag(tag: str | None, refs: dict[str, str], since: list[str]) -> None:
    if tag:
        on_origin = refs.get(f"refs/tags/{tag}")
        where = "HEAD" if commit_of(tag) == head() else short(commit_of(tag))
        pushed = ("yes" if on_origin == commit_of(tag) else
                  "NO" if not on_origin else "DIFFERENT commit")
        row("Last tag", f"{tag} at {where}, on origin: {pushed}")
    else:
        row("Last tag", "none")
    row("Since the tag", f"{len(since)} commits" + (":" if since else ""))
    list_lines(since, " " * 17)


def status_version(p: Project, tag_version: str | None) -> None:
    if p.version_from_tag:
        at_head = tag_at_head()
        row("Version", f"HEAD builds as {at_head[1:]}" if at_head
            else f"HEAD is untagged (builds as a .dev version after {tag_version})")
    else:
        version = pyproject_version((ROOT / "pyproject.toml").read_text())
        tagged = "tagged" if commit_of(version_tag(version)) else "not tagged yet"
        row("Version", f"pyproject.toml says {version} ({tagged})")


def status_pypi(p: Project, tag_version: str | None) -> bool | None:
    """Print the PyPI rows; return whether the last tag's version is on PyPI."""
    versions = pypi_versions(p.dist)
    tag_on_pypi = pypi_has(p.dist, tag_version) if tag_version else None
    if versions is None:
        row("PyPI", "could not reach pypi.org")
        return None
    newest = versions[-1] if versions else "nothing"
    when = pypi_upload_time(p.dist, newest) if versions else ""
    row("PyPI", f"newest {newest}" + (f", uploaded {when}" if when else ""))
    if tag_version and tag_version != newest:
        row("", f"{tag_version}: {'on PyPI' if tag_on_pypi else 'NOT on PyPI'}")
    return tag_on_pypi


def status_pin(p: Project) -> None:
    if not p.pin_dist:
        return
    pin = pin_of(p, (ROOT / "pyproject.toml").read_text())
    has = pypi_has(p.pin_dist, pin) if pin else None
    avail = "unknown" if has is None else "yes" if has else "NO"
    row("Pin", f"{p.pin_dist}=={pin}, on PyPI: {avail}")
    newest = (pypi_versions(p.pin_dist) or [None])[-1]
    if pin and newest and (version_key(newest) or ()) > (version_key(pin) or ()):
        row("", f"newer on PyPI: {newest}")
    hpc = hpc_pin_of(p)
    if not (hpc and p.pin_repo and pin):
        return
    try:
        tag_commit = remote_refs(p.pin_repo, f"refs/tags/v{pin}").get(f"refs/tags/v{pin}")
    except Failure:
        tag_commit = None
    if not tag_commit:
        match = "(fork tag not found)"
    elif tag_commit.startswith(hpc):
        match = f"= fork tag v{pin}"
    else:
        match = f"!= fork tag v{pin} ({short(tag_commit)})"
    row("", f"{p.hpc_requirements}: commit {short(hpc)} {match}")


def status_images(p: Project, tag: str | None) -> None:
    if not (p.images_workflow and tag and github_slug()):
        return
    runs = workflow_runs(p.images_workflow, commit_of(tag) or "")
    if runs is None:
        row("Images", "could not reach the GitHub API")
    elif not runs:
        row("Images", f"no {p.images_workflow} run for {tag}'s commit")
    else:
        r = runs[0]
        outcome = f", {r['conclusion']}" if r.get("conclusion") else ""
        row("Images", f"{r.get('name')} for {tag}: {r.get('status')}{outcome}  {r.get('html_url')}")


def cmd_status(p: Project) -> None:
    heading(f"{p.dist} release status")
    fetch_origin(required=False)
    status_branch(p)
    tag = last_tag_before_head()
    tag_version = tag[1:] if tag else None
    try:
        refs = remote_refs("origin", "refs/tags/v*")
    except Failure:
        refs = {}
        print("warning: could not list origin's tags")
    since = commits_between(tag)
    status_tag(tag, refs, since)
    status_version(p, tag_version)
    tag_on_pypi = status_pypi(p, tag_version)
    status_pin(p)
    status_images(p, tag)
    if p.version_from_tag and commit_of("upstream/main"):
        n = len(git("rev-list", "HEAD..upstream/main").split())
        row("Upstream", f"upstream/main has {n} commits not in HEAD (as of the last fetch)")

    print()
    tag_pushed = bool(tag and refs.get(f"refs/tags/{tag}") == commit_of(tag))
    pyproject_ahead = (not p.version_from_tag and tag_version is not None and
                       pyproject_version((ROOT / "pyproject.toml").read_text()) != tag_version)
    if tag and (not tag_pushed or tag_on_pypi is False):
        missing = [what for what, done in (("pushed", tag_pushed),
                                           ("on PyPI", tag_on_pypi is not False)) if not done]
        print(f"Next: make release-publish  ({tag} is not {' or '.join(missing)} yet)")
    elif since:
        print(f"Next: make release-prepare  ({len(since)} commits since {tag})")
    elif pyproject_ahead:
        print("Next: pyproject.toml has a version with no tag: make release-prepare")
    else:
        print("Next: nothing to release.")


# --------------------------------------------------------------------------- prepare


def check_branch(p: Project) -> None:
    branch = current_branch()
    if branch != p.branch and not confirm(
            f"You're on {branch}, not {p.branch}, the release branch. Release from {branch}?",
            False):
        raise Failure(f"stopped: `git switch {p.branch}` and run it again.")


def require_clean() -> None:
    dirty = dirty_files()
    if dirty:
        listing = "\n  ".join(dirty[:SHOW])
        raise Failure(f"the working tree has uncommitted changes; commit or stash them first:\n"
                      f"  {listing}")


def require_not_behind(branch: str) -> None:
    ab = ahead_behind(branch)
    if ab and ab[1]:
        raise Failure(f"origin/{branch} has {ab[1]} commits you don't have: "
                      f"`git pull --ff-only` first.")


def check_new_version(p: Project, last: str | None):
    def check(value: str) -> str | None:
        key = version_key(value)
        if not key:
            return "use X.Y.Z, optionally with aN, bN or rcN, or .postN (e.g. 1.0.0rc5)"
        if last and key <= (version_key(last) or ()):
            return f"must be newer than {last}, the last tag"
        if commit_of(version_tag(value)):
            return f"tag v{value} already exists"
        if pypi_has(p.dist, value):
            return f"{value} is already on PyPI"
        return None
    return check


def ask_identity() -> tuple[str, str]:
    name = git("config", "user.name", check=False)
    email = git("config", "user.email", check=False)
    default = f"{name} <{email}>" if name and email else ""
    value = ask("Author for the commit and tag", default,
                lambda v: None if re.match(r"^[^<>]+ <[^<>@\s]+@[^<>\s]+>$", v)
                else "write it as: Name <email>")
    m = re.match(r"^(.+?) <(.+)>$", value)
    assert m  # checked above
    return m.group(1), m.group(2)


def as_author(identity: tuple[str, str]) -> list[str]:
    return ["-c", f"user.name={identity[0]}", "-c", f"user.email={identity[1]}"]


def draft_changelog(p: Project, version: str, date: str, commits: list[str]) -> str:
    groups = {"feat": "Added", "fix": "Fixed", "perf": "Faster", "build": "Build",
              "docs": "Docs"}
    sections: dict[str, list[str]] = {}
    for line in commits:
        sha, _, subject = line.partition(" ")
        if subject.startswith("build(release)"):
            continue
        kind = re.match(r"^(\w+)", subject)
        title = groups.get(kind.group(1) if kind else "", "Other")
        sections.setdefault(title, []).append(f"- {subject} ({sha})")
    lines = [f"## {version} ({date})", "", DRAFT_MARK]
    if is_prerelease(version):
        lines += [f'Install it by naming the version: `pip install "{p.dist}=={version}"`.', ""]
    for title in ("Added", "Fixed", "Faster", "Build", "Docs", "Other"):
        if title in sections:
            lines += [f"### {title}", "", *sections[title], ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def write_changelog(p: Project, version: str, date: str, commits: list[str]) -> bool:
    """Insert a draft section unless one exists. Returns True when the file changed."""
    path = ROOT / (p.changelog or "")
    text = path.read_text()
    if re.search(rf"^## {re.escape(version)}\b", text, re.M):
        print(f"{p.changelog} already has a {version} section; it's kept.")
        if confirm(f"Open {p.changelog} to look at it?", False):
            edit_file(path, p.changelog or "")
        return path.name in {Path(f).name for f in dirty_files()}
    draft = draft_changelog(p, version, date, commits)
    m = re.search(r"^## ", text, re.M)
    if m:
        text = text[:m.start()] + draft + "\n" + text[m.start():]
    else:
        text = text.rstrip() + "\n\n" + draft
    path.write_text(text)
    print(f"Added a draft {version} section to {p.changelog}, from the commit subjects.")
    edit_until_written(path, DRAFT_MARK)
    return True


def bump_version_files(p: Project, olds: list[str], new: str) -> list[str]:
    changed = []
    for name in p.version_files:
        path = ROOT / name
        if not path.exists():
            print(f"warning: {name} is missing; skipped")
            continue
        text = path.read_text()
        if name == "pyproject.toml":
            updated = re.sub(r'^(version\s*=\s*")[^"]+(")', rf"\g<1>{new}\g<2>", text, count=1,
                             flags=re.M)
            count = int(updated != text)
        else:
            updated, count = text, 0
            for old in olds:
                updated, n = version_pattern(old).subn(new, updated)
                count += n
        if updated != text:
            path.write_text(updated)
            changed.append(name)
        print(f"  {name}: {count} replaced")
    for old in olds:
        others = [f for f in git("grep", "-l", "-F", old, check=False).splitlines()
                  if f not in p.version_files and f != p.changelog]
        if others:
            print(f"  also mention {old}, left as they are: {', '.join(others)}")
    return changed


def set_hpc_pin(p: Project, pin: str) -> list[str]:
    """Point the HPC requirements' git pin at the fork tag of `pin`."""
    hpc = hpc_pin_of(p)
    if hpc is None or not p.pin_repo or not p.hpc_requirements or not p.pin_dist:
        return []
    try:
        target = remote_refs(p.pin_repo, f"refs/tags/v{pin}").get(f"refs/tags/v{pin}")
    except Failure as exc:
        print(f"warning: could not list the fork's tags ({exc}); {p.hpc_requirements} unchanged")
        return []
    if not target:
        print(f"warning: the fork has no tag v{pin}; {p.hpc_requirements} keeps {short(hpc)}")
        return []
    if target.startswith(hpc):
        print(f"  {p.hpc_requirements} already pins v{pin} ({short(target)})")
        return []
    if not confirm(f"{p.hpc_requirements} pins echopype at {short(hpc)}; tag v{pin} is "
                   f"{short(target)}. Point it at the tag's commit?", True):
        return []
    path = ROOT / p.hpc_requirements
    text = re.sub(rf"^({re.escape(p.pin_dist)} @ git\+\S+@)[0-9a-f]{{7,40}}",
                  rf"\g<1>{target}", path.read_text(), count=1, flags=re.M)
    path.write_text(re.sub(r"(at tag )v\d[\w.]*", rf"\g<1>v{pin}", text))
    print(f"  {p.hpc_requirements}: echopype at {target} (v{pin})")
    return [p.hpc_requirements]


def set_pin(p: Project, current: str | None) -> list[str]:
    """Ask for the fork version to pin; update pyproject.toml and the HPC requirements."""
    if not p.pin_dist or current is None:
        return []
    changed: list[str] = []
    newest = (pypi_versions(p.pin_dist) or [None])[-1]
    note = f" (newest on PyPI: {newest})" if newest and newest != current else ""
    print(f"\n{p.pin_dist} is pinned to =={current}{note}.")
    pin = ask(f"{p.pin_dist} version to pin", current,
              lambda v: None if version_key(v) else "not a version")
    if pin != current:
        if pypi_has(p.pin_dist, pin) is False and not confirm(
                f"{p.pin_dist} {pin} isn't on PyPI. `make release-publish` will refuse to push "
                "until it is. Pin it anyway?", False):
            raise Failure("stopped: publish the fork first (make release-publish in echopype).")
        path = ROOT / "pyproject.toml"
        path.write_text(re.sub(
            rf'^({re.escape(p.pin_dist)}\s*=\s*\{{\s*version\s*=\s*"==)[^"]+',
            rf"\g<1>{pin}", path.read_text(), count=1, flags=re.M))
        changed.append("pyproject.toml")
        print(f"  pyproject.toml: {p.pin_dist}=={pin}")
    return changed + set_hpc_pin(p, pin)


def edit_release_files(p: Project, version: str, current: str, last: str | None,
                       commits: list[str]) -> list[str]:
    """Change what a release changes; return the files to commit."""
    if p.version_from_tag:
        if p.status_doc and confirm(
                f"Edit {p.status_doc} before tagging (e.g. note what {version} fixes)?", False):
            edit_file(ROOT / p.status_doc, p.status_doc)
            if p.status_doc in dirty_files():
                return [p.status_doc]
        return []
    date = ask("Release date for the changelog", dt.date.today().isoformat(),
               lambda v: None if re.match(r"^\d{4}-\d{2}-\d{2}$", v) else "use YYYY-MM-DD")
    olds = [v for v in dict.fromkeys([current, last]) if v and v != version]
    print(f"\nVersion strings {' and '.join(olds)} -> {version}:")
    touched = bump_version_files(p, olds, version)
    touched += set_pin(p, pin_of(p, (ROOT / "pyproject.toml").read_text()))
    print()
    if p.changelog and write_changelog(p, version, date, commits):
        touched.append(p.changelog)
    return sorted(set(touched))


def cmd_prepare(p: Project) -> None:
    heading(f"prepare a {p.dist} release")
    check_branch(p)
    require_clean()
    fetch_origin(required=True)
    require_not_behind(current_branch())

    tag = last_tag_before_head()
    last = tag[1:] if tag else None
    commits = commits_between(tag)
    if not commits:
        print(f"Nothing to release: no commits since {tag}.")
        return
    print(f"{len(commits)} commits since {tag or 'the start'}:")
    list_lines(commits, "  ", 40)
    print()

    current = (last if p.version_from_tag else
               pyproject_version((ROOT / "pyproject.toml").read_text())) or ""
    untagged = (not p.version_from_tag and current != last
                and not commit_of(version_tag(current)) and not pypi_has(p.dist, current))
    default = current if untagged else bump(last or current or "0.1.0", p.bump_final_to)
    version = ask("New version", default, check_new_version(p, last))

    touched = edit_release_files(p, version, current, last, commits)
    extra = [f for f in dirty_files() if f not in touched]
    if extra:
        print(f"warning: these changed files stay out of the release commit: {', '.join(extra)}")
    if touched:
        print("\n" + git("diff", "--stat", "--", *touched))

    # oceanstream: check the edited files before committing them. The fork's version comes
    # from the tag, so it is built from a clean clone once the commit (if any) is made.
    if not p.version_from_tag and confirm("\nBuild and check the package from these files now?",
                                          True):
        with tempfile.TemporaryDirectory(prefix="release-dist-") as out:
            build(p, version, "worktree", Path(out))

    print()
    identity = ask_identity()
    if touched:
        message = ask("Commit message", p.commit_message.format(version=version))
        if not confirm(f"Commit {', '.join(touched)}?", True):
            raise Failure("stopped before committing; the edited files are left as they are.")
        git("add", "--", *touched)
        git(*as_author(identity), "commit", "--quiet", "-m", message)
        print(f"Committed {short(head())} {message}")

    if p.version_from_tag and confirm(f"\nBuild and check {version} from a clean clone now?",
                                      True):
        with tempfile.TemporaryDirectory(prefix="release-dist-") as out:
            build(p, version, "head", Path(out))

    tag_message = ask("\nTag message", p.tag_message.format(version=version))
    if not confirm(f"Create the annotated tag v{version} at {short(head())}?", True):
        raise Failure("stopped before tagging.")
    git(*as_author(identity), "tag", "-a", version_tag(version), "-m", tag_message)
    print(f"Tagged v{version}. Nothing is pushed yet.")
    print("\nNext: make release-publish")
    if p.pin_dist:
        print(f"      (it refuses to push until the pinned {p.pin_dist} is on PyPI)")


# --------------------------------------------------------------------------- publish


def publish_checks(p: Project, version: str) -> bool:
    """Check the tag and the pin; return whether the version is already on PyPI."""
    tag = version_tag(version)
    dirty = dirty_files()
    if dirty:
        print(f"note: {len(dirty)} files have uncommitted changes; the build uses {tag}, not them.")
    tagged_pyproject = git("show", f"{tag}:pyproject.toml")
    if not p.version_from_tag and pyproject_version(tagged_pyproject) != version:
        raise Failure(f"{tag}'s pyproject.toml says {pyproject_version(tagged_pyproject)}, "
                      f"not {version}")
    on_pypi = pypi_has(p.dist, version)
    if on_pypi is None:
        raise Failure("could not reach pypi.org to check whether the version is there")
    if on_pypi:
        print(f"{p.dist} {version} is already on PyPI; only the push is left to check.")
    if p.pin_dist:
        pin = pin_of(p, tagged_pyproject)
        has = pypi_has(p.pin_dist, pin) if pin else True
        if has is None:
            raise Failure(f"could not reach pypi.org to check {p.pin_dist}=={pin}")
        if not has:
            raise Failure(f"{tag} pins {p.pin_dist}=={pin}, which isn't on PyPI. Publish the fork "
                          "first: the image build and `pip install` both need it.")
        print(f"{p.dist} {version} pins {p.pin_dist}=={pin}, which is on PyPI.")
    return on_pypi


def build_for_upload(p: Project, version: str) -> list[Path]:
    """Build from the tag; keep the files in dist/ in case the upload is redone by hand."""
    dist_dir = ROOT / "dist"
    dist_dir.mkdir(exist_ok=True)
    files = []
    with tempfile.TemporaryDirectory(prefix="release-dist-") as out:
        built = build(p, version, version_tag(version), Path(out))
        prefixes = (f"{p.dist}-", f"{p.dist.replace('-', '_')}-")
        for old in dist_dir.iterdir():
            if old.is_file() and old.name.startswith(prefixes):
                old.unlink()
        for f in built:
            shutil.copy2(f, dist_dir / f.name)
            files.append(dist_dir / f.name)
    return files


def branch_to_push(p: Project, remote_branch: str | None) -> list[str]:
    """Commits of the release branch that origin lacks; raises when they have diverged."""
    local_branch = commit_of(p.branch)
    if not local_branch or local_branch == remote_branch:
        return []
    if remote_branch and not commit_of(remote_branch):
        raise Failure(f"origin/{p.branch} has commits you don't have: pull first.")
    if remote_branch and git_ok("merge-base", "--is-ancestor", local_branch, remote_branch):
        return []  # behind origin: nothing of it to push
    if remote_branch and not git_ok("merge-base", "--is-ancestor", remote_branch, local_branch):
        raise Failure(f"{p.branch} and origin/{p.branch} have diverged: pull first.")
    return commits_between(remote_branch, p.branch) or [f"(new branch {p.branch})"]


def push_release(p: Project, tag: str) -> None:
    """Push the release branch and the tag after a confirmation; stop if the tag stays local."""
    tag_commit = commit_of(tag) or ""
    refs = remote_refs("origin", f"refs/heads/{p.branch}", f"refs/tags/{tag}")
    remote_tag = refs.get(f"refs/tags/{tag}")
    if remote_tag and remote_tag != tag_commit:
        raise Failure(f"origin has a {tag} on another commit ({short(remote_tag)}); "
                      "sort that out by hand.")
    branch_commits = branch_to_push(p, refs.get(f"refs/heads/{p.branch}"))
    if not git_ok("merge-base", "--is-ancestor", tag_commit, p.branch):
        print(f"note: {tag} is not on {p.branch}")
    targets = ([f"refs/heads/{p.branch}"] if branch_commits else []) + (
        [] if remote_tag else [f"refs/tags/{tag}"])
    if not targets:
        print(f"\n{p.branch} and {tag} are already on origin.")
        return
    print(f"\nTo push to origin ({github_slug() or git('remote', 'get-url', 'origin')}):")
    if branch_commits:
        later = len(commits_between(tag, p.branch))
        print(f"  {p.branch}: {len(branch_commits)} commits"
              + (f", {later} of them after {tag}" if later else ""))
        list_lines(branch_commits, "    ")
    if not remote_tag:
        print(f"  {tag} -> {short(tag_commit)}")
    if p.push_note:
        print(f"  {p.push_note}")
    if confirm("Push them?", False):
        for target in targets:
            run(["git", "push", "origin", f"{target}:{target}"], capture=False)
    elif not remote_tag:
        raise Failure(f"stopped: {tag} isn't on GitHub, so it isn't uploaded to PyPI either. "
                      f"The built files are in {ROOT / 'dist'}.")


def upload_release(p: Project, version: str, files: list[Path]) -> None:
    repository = ask("\nUpload to pypi or testpypi", "pypi",
                     lambda v: None if v in ("pypi", "testpypi") else "pypi or testpypi")
    print("Files: " + ", ".join(f.name for f in files))
    if not confirm(f"Upload {p.dist} {version} to {repository}? A version can be uploaded "
                   "only once.", False):
        print(f"Not uploaded. The files stay in {ROOT / 'dist'}; run this step again later.")
        return
    upload = [tool_python(), "-m", "twine", "upload"]
    if repository == "testpypi":
        upload += ["--repository", "testpypi"]
    run([*upload, *map(str, files)], capture=False)
    print("Waiting for the index to list it ...")
    found = False
    for _ in range(12):
        found = bool(pypi_has(p.dist, version, repository))
        if found:
            break
        time.sleep(10)
    url = f"{pypi_base(repository)}/project/{p.dist}/{version}/"
    print(f"\n{p.dist} {version} {'is on' if found else 'was uploaded, not listed yet on'} "
          f"{repository}: {url}")
    install = f'pip install "{p.dist}=={version}"'
    if repository == "testpypi":
        install = ("pip install --index-url https://test.pypi.org/simple/ "
                   f'--extra-index-url https://pypi.org/simple/ "{p.dist}=={version}"')
    print(f"Install: {install}")


def cmd_publish(p: Project) -> None:
    heading(f"publish a {p.dist} release")
    fetch_origin(required=True)
    default = (tag_at_head() or last_tag_before_head() or "v")[1:]
    version = ask("Version to publish", default,
                  lambda v: None if commit_of(version_tag(v)) else
                  f"there's no tag v{v}: run make release-prepare first")
    on_pypi = publish_checks(p, version)
    # Build and check before anything leaves the machine.
    files = [] if on_pypi else build_for_upload(p, version)
    push_release(p, version_tag(version))
    if files:
        upload_release(p, version, files)
    for line in p.after_publish:
        print(f"\n{line}")



# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("status", "prepare", "publish"))
    args = parser.parse_args()
    # The Makefile exports PYTHONPATH=oceanstream/ for its other targets; keep it out of the
    # isolated build environments.
    os.environ.pop("PYTHONPATH", None)
    try:
        project = detect_project()
        {"status": cmd_status, "prepare": cmd_prepare, "publish": cmd_publish}[args.step](project)
    except Failure as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
