forge_pyproject   := "packages/genesis-forge/pyproject.toml"
runtime_pyproject := "packages/genesis-forge-runtime/pyproject.toml"
studio_pyproject  := "packages/genesis-forge-studio/pyproject.toml"
versions          := "uv run --frozen python scripts/versions.py"

[private]
default:
    @{{just_executable()}} --list

# Delete build output
clean:
    rm -rf dist/ build/ *.egg-info/

# Lint with ruff
lint:
    uv run ruff check .

# Run the tests
test:
    uv run pytest -v

# Train every example (or the named ones) for one iteration on the CPU
smoke *EXAMPLES:
    uv run python scripts/smoke_examples.py {{EXAMPLES}}

# Create a project from the copier template, and train it for one iteration on the CPU
smoke-template:
    #!/usr/bin/env bash
    set -euo pipefail
    dir=$(mktemp -d)
    trap 'rm -rf "$dir"' EXIT
    # --vcs-ref HEAD includes uncommitted changes to the template
    uvx copier copy --quiet --defaults --vcs-ref HEAD \
        --data genesis_forge_path="$PWD/packages/genesis-forge" . "$dir"
    cd "$dir"
    # uv caches the local package by version, so rebuild it to pick up the repo's changes
    uv run --reinstall-package genesis-forge python train.py -n 16 -d cpu -i 1

# Both packages are released together by default. The -forge and -runtime
# variants of build, deploy, and version release one package on its own, for a
# patch that only touches that package.

# The studio has versions of its own, so it's only released by its -studio variants.

# Lint, test, and build both packages into dist/
build: clean check-version lint test
    uv build --package genesis-forge
    uv build --package genesis-forge-runtime

# Lint, test, and build genesis-forge alone into dist/
build-forge: clean check-version lint test
    uv build --package genesis-forge

# Lint, test, and build genesis-forge-runtime alone into dist/
build-runtime: clean check-version lint test
    uv build --package genesis-forge-runtime

# Lint, test, and build the studio, with its frontend, into dist/
build-studio: clean check-version lint test studio-check studio-build
    uv build --package genesis-forge-studio

# Upload both packages to PyPI
deploy: check-tag build
    uv run twine upload dist/*

# Upload genesis-forge alone to PyPI
deploy-forge: check-tag-forge build-forge
    uv run twine upload dist/*

# Upload genesis-forge-runtime alone to PyPI
deploy-runtime: check-tag-runtime build-runtime
    uv run twine upload dist/*

# Upload the studio alone to PyPI
deploy-studio: check-tag-studio build-studio
    uv run twine upload dist/*

# Build the studio's frontend into the package, where gf-studio serves it from
studio-build:
    cd packages/genesis-forge-studio/frontend && npm ci && npm run build

# Type check, lint, check the formatting of, and test the studio's frontend
studio-check:
    cd packages/genesis-forge-studio/frontend && npm ci && npm run check

# Develop the studio's frontend: gf-studio serves the API, Vite serves the app on :5173
studio-dev:
    #!/usr/bin/env bash
    set -euo pipefail
    # Vite forwards to this port, so it would send the studio's requests to whatever has it
    if (exec 3<>/dev/tcp/127.0.0.1/8765) 2>/dev/null; then
        echo "Port 8765 is already in use. Stop the app that has it, which may be another gf-studio." >&2
        exit 1
    fi
    # Without a port, it would use any free one if this one were taken
    uv run gf-studio --no-browser --port 8765 & pid=$!
    trap 'kill $pid' EXIT
    cd packages/genesis-forge-studio/frontend && npm install
    # The studio takes a few seconds to start, and until it does, every API request Vite
    # forwards to it is logged as an error
    until curl -s -o /dev/null http://127.0.0.1:8765; do
        kill -0 $pid 2>/dev/null || { echo "gf-studio didn't start; see its error above" >&2; exit 1; }
        sleep 0.2
    done
    npm run dev

# Build the docs and copy the llms files to the repo root
docs:
    uv pip install -r ./docs/requirements.txt
    uv run mkdocs build
    cp dist/docs/llms.txt llms.txt
    cp dist/docs/llms-full.txt llms-full.txt

# Live-reloading docs preview
docs-serve:
    uv pip install -r ./docs/requirements.txt
    uv run mkdocs serve

# Bump both packages to V, commit, and tag vV
version V:
    @{{versions}} bump all "{{V}}"
    uv version --frozen --package genesis-forge-runtime {{V}}
    uv version --frozen --package genesis-forge {{V}}
    uv add --package genesis-forge "$({{versions}} pin)"
    {{just_executable()}} check-version
    git add {{forge_pyproject}} {{runtime_pyproject}} uv.lock
    git commit -m "Version {{V}}"
    git tag -a "v{{V}}" -m "Version {{V}}"
    @echo "Tagged v{{V}}. Push with: git push && git push origin v{{V}}"

# Its runtime pin is raised to the workspace's runtime version, the one it was
# tested with.

# Patch genesis-forge alone to V, commit, and tag genesis-forge-vV
version-forge V:
    @{{versions}} bump genesis-forge "{{V}}"
    uv version --frozen --package genesis-forge {{V}}
    uv add --package genesis-forge "$({{versions}} pin)"
    {{just_executable()}} check-version
    git add {{forge_pyproject}} uv.lock
    git commit -m "genesis-forge {{V}}"
    git tag -a "genesis-forge-v{{V}}" -m "genesis-forge {{V}}"
    @echo "Tagged genesis-forge-v{{V}}. Push with: git push && git push origin genesis-forge-v{{V}}"

# genesis-forge's pin already accepts any patch of the same minor, so it is untouched.

# Patch genesis-forge-runtime alone to V, commit, and tag genesis-forge-runtime-vV
version-runtime V:
    @{{versions}} bump genesis-forge-runtime "{{V}}"
    uv version --frozen --package genesis-forge-runtime {{V}}
    uv lock
    {{just_executable()}} check-version
    git add {{runtime_pyproject}} uv.lock
    git commit -m "genesis-forge-runtime {{V}}"
    git tag -a "genesis-forge-runtime-v{{V}}" -m "genesis-forge-runtime {{V}}"
    @echo "Tagged genesis-forge-runtime-v{{V}}. Push with: git push && git push origin genesis-forge-runtime-v{{V}}"

# The first release can keep the version it already has, which leaves nothing to commit.

# Set the studio's version to V, commit, and tag genesis-forge-studio-vV
version-studio V:
    @{{versions}} bump genesis-forge-studio "{{V}}"
    uv version --frozen --package genesis-forge-studio {{V}}
    uv lock
    {{just_executable()}} check-version
    git add {{studio_pyproject}} uv.lock
    git diff --cached --quiet || git commit -m "genesis-forge-studio {{V}}"
    git tag -a "genesis-forge-studio-v{{V}}" -m "genesis-forge-studio {{V}}"
    @echo "Tagged genesis-forge-studio-v{{V}}. Push with: git push && git push origin genesis-forge-studio-v{{V}}"

# The rules are in scripts/versions.py.

# Check the packages share a major.minor, the runtime pin matches, and uv.lock is current
check-version:
    uv sync --locked
    @{{versions}} check

# Only tagged commits get published, so what is on PyPI is always something
# `git checkout <tag>` can reproduce.

# Check HEAD is tagged for a release of both packages
check-tag:
    @{{versions}} check-tag all

# Check HEAD is tagged for a release of genesis-forge
check-tag-forge:
    @{{versions}} check-tag genesis-forge

# Check HEAD is tagged for a release of genesis-forge-runtime
check-tag-runtime:
    @{{versions}} check-tag genesis-forge-runtime

# Check HEAD is tagged for a release of the studio
check-tag-studio:
    @{{versions}} check-tag genesis-forge-studio
