# Releasing spc-core

A release is a version number on PyPI, a matching `vX.Y.Z` tag, and the same commit on GitHub. PyPI never lets a
version be uploaded twice, even after deleting it (a broken release can only be *yanked*: hidden from new installs,
still there for anyone who pinned it), so the built files are checked thoroughly before uploading.

Release spc-core before superset-spc: superset-spc depends on it, and its release checks install it from PyPI.

Between releases, main carries a development version: the next patch's (`0.1.1.dev0` after 0.1.0), or the next
minor's (`0.2.0.dev0`) once main has a change that breaks the API, together with widening superset-spc's `spc-core`
requirement. It sorts after the last release and before the next, so nothing built from main is mistaken for a
release.

## Background, briefly

- `python -m build` makes two files in `dist/`: a **wheel** (`.whl`, the installed files as a zip: what pip installs)
  and an **sdist** (`.tar.gz`, the source and tests: what pip builds from when no wheel fits, and what Linux
  distributions package). spc-core is pure Python, so one `py3-none-any` wheel serves every platform.
- `twine` uploads them. `twine check` validates the metadata and that the README renders on PyPI.
- Uploads authenticate with an **API token**: user name `__token__`, password the token (`pypi-...`).

## One-time setup

1. A [pypi.org](https://pypi.org/account/register/) account with two-factor authentication (required for uploading).
2. An API token, scope "Entire account" (a project-scoped token needs the project to exist, and the first upload is
   what creates it). twine asks for it on each upload; or put it in `~/.pypirc` (then `chmod 600 ~/.pypirc`):

   ```ini
   [pypi]
   username = __token__
   password = pypi-...
   ```

3. A virtualenv for the release tools, outside the repo:

   ```bash
   python3 -m venv ~/.venvs/release && ~/.venvs/release/bin/pip install build twine
   ```

4. Docker, for `scripts/check_dist.sh`.

## Each release

1. **Prepare** on a branch: set `__version__` in `src/spc_core/__init__.py` to the release version (e.g. `0.1.1.dev0`
   becomes `0.1.1`), and give the version's CHANGELOG.md entry its date. Merge into main on Gitea.

2. **Tag** the merge commit on main and push the tag to Gitea:

   ```bash
   git checkout main && git pull
   git tag -a v0.1.0 -m "spc-core 0.1.0"
   git push origin v0.1.0
   ```

3. **Build** from a fresh clone of the tag, so nothing untracked in a working copy (stale bytecode, local files) ends
   up in the package:

   ```bash
   rm -rf /tmp/spc-release && git clone --branch v0.1.0 --depth 1 "$(git remote get-url origin)" /tmp/spc-release
   cd /tmp/spc-release
   ~/.venvs/release/bin/python -m build
   ~/.venvs/release/bin/twine check dist/*
   ```

4. **Check** the built files: the sdist's tests against the installed wheel, on each supported Python and with the
   lowest declared dependency versions:

   ```bash
   scripts/check_dist.sh
   ```

5. **Push to GitHub**, so the links on the PyPI page resolve. The `github` remote's push URL is parked on purpose
   (day-to-day pushes go to Gitea); push explicitly, from your checkout (not the shallow release clone):

   ```bash
   git push git@github.com:DangerousWhenWet/spc.git main v0.1.0
   ```

6. **Upload to PyPI**, then check https://pypi.org/project/spc-core/ (README, links, classifiers) and a plain
   `pip install spc-core` in a clean virtualenv:

   ```bash
   ~/.venvs/release/bin/twine upload dist/*
   ```

7. **After the first release only:** create a token scoped to the spc-core project, use it from now on, and delete the
   entire-account token.

8. Optionally, a GitHub release for the tag, with the CHANGELOG entry as its notes.

9. **Open the next version**, committed straight to main: set `__version__` to the next patch's development version
   (`0.1.1.dev0` after 0.1.0) and add an empty `## Unreleased` CHANGELOG section.

## If something is wrong after uploading

Fix it and release the next patch version (0.1.1). If the broken version must not be installed, yank it on PyPI
(project → Manage → Releases → Options → Yank) with a reason.
