# Maintainer notes

The canonical repository is [github.com/coppit/ffswak](https://github.com/coppit/ffswak). Bugs and feature requests are
filed in its [issue tracker](https://github.com/coppit/ffswak/issues).

## Publishing a release

The `Package` GitHub Actions workflow runs the test suite on every supported Python version (3.11 through 3.15), runs
Ruff, and checks the distribution: `check-manifest` fails when a tracked file is missing from the source distribution or
it has a file that isn't tracked (list a tracked file that should stay out of it under `[tool.check-manifest]` in
`pyproject.toml`), and `twine check` validates the metadata. It runs on every push to `main`, on every pull request, and
by hand from the Actions tab ("Run workflow"). A pull request tests only the oldest and newest supported versions. A
push to `main` tests every version, but skips each one that already passed on a pull request for the same tree: a
passing test job uploads a marker artifact named after `git rev-parse HEAD^{tree}`, kept for 14 days. So after a pull
request merges, `main` usually tests only the versions the pull request didn't. Manual runs and releases test every
version. A new push to a pull request cancels the pull request's older run. It also tests Python's next development
version (currently 3.16), but a failure there doesn't fail the build. It installs FFmpeg on Ubuntu 24.04; the tests
require stabilization support and fail if it is missing. These checks do not publish anything. Branch protection
requires the `build-and-install` job, which fails unless the tests passed on every Python version the run planned, so
keep that job's name when changing the workflow.

The `macOS` workflow runs the test suite on macOS with Homebrew's `ffmpeg-full`. GitHub's macOS runners are scarce and
installing FFmpeg there takes a few minutes, so it runs only on pushes to `main`, before every release, and by hand from
the Actions tab. To run it on a pull request, add the `macos` label to the pull request; later pushes run it again while
the label stays. When it passed on a pull request, the push to `main` for the same tree skips it.

The `Publish to PyPI` workflow builds and publishes when a tag named `v<version>` is pushed. It refuses to publish when
the tag does not match the version in `pyproject.toml`, or when the top release in `CHANGELOG.md` is not that version
with a date, or has no comparison link at the bottom. It installs the built wheel in a clean environment and runs it. It
calls the `Package` and `macOS` workflows and requires all their checks to pass before publishing. Merely changing the
version in `pyproject.toml` and pushing a branch does not publish a release; you must push the Git tag separately. The
project's PyPI trusted publisher is configured for `coppit/ffswak`, workflow `publish.yml`, and environment `pypi`.
Publishing requires approval in that GitHub environment. After the upload, the workflow creates a GitHub release for the
tag, with the version's `CHANGELOG.md` section as its notes and the wheel and source distribution attached.

## Manual package test

The `Publish to PyPI` workflow performs this check automatically. Run it locally before a release when you want to
inspect the exact package that will be uploaded:

```sh
uv build --no-sources
smoke_dir="$(mktemp -d)"
uv venv "$smoke_dir" --python 3.11
uv pip install --python "$smoke_dir/bin/python" dist/*.whl
"$smoke_dir/bin/ffswak" --help
rm -rf "$smoke_dir"
```

This builds both the source distribution and wheel, then installs the wheel in an otherwise empty environment. The help
command confirms that the installed console script starts; normal operation also requires `ffmpeg` and `ffprobe`.

## Release checklist

1. Update the version in `pyproject.toml`, and in `CHANGELOG.md` rename the `Unreleased` section to the new version
   and today's date, start a new empty `Unreleased` section, and update the comparison links at the bottom.
2. Install the development environment and run the checks:

   ```sh
   uv sync --group test --group lint
   uv run pytest
   uv run ruff check .
   ```

3. Run the manual package test above if you want to inspect the release artifact locally.
4. Commit the version change, including `uv.lock`, which `uv sync` updated to record the new version. The `Package`
   workflow runs `uv sync --locked` and fails if the lockfile is out of date. Push and confirm that the workflow passes
   on GitHub.
5. Create and push the matching tag. For example, version `0.1.0` uses tag `v0.1.0`:

   ```sh
   git tag v0.1.0
   git push origin v0.1.0
   ```

6. Approve the `pypi` GitHub environment, if it requires review. The `Publish to PyPI` workflow then uploads
   the package and creates the GitHub release.
7. Confirm the new version on PyPI and test it without a persistent installation:

   ```sh
   uvx --from 'ffswak==0.1.0' ffswak --help
   ```

   Replace `0.1.0` with the version just published.

## Documentation updates

Commit and push documentation changes to update the GitHub README and guides. No version bump or release tag is needed.
PyPI displays the README bundled with the published release, so updating its description requires a new release.
A documentation-only patch release such as `0.1.1` is sufficient; there is no need to jump to `0.2.0`.

## Repository links in package metadata

The `Repository` and `Issues` links in `pyproject.toml` are shown by package indexes. Keep them pointed at the canonical
GitHub repository and its issue tracker.
