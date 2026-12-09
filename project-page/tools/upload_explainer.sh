#!/usr/bin/env bash
# Upload the project page's explainer video to its release.
#
# Run from the repository root, after make_explainer.sh:
#
#   bash project-page/tools/upload_explainer.sh
#
# project-page/static/videos/explainer.mp4 is gitignored: each cut is
# about 12 MB, and nine versions of it were two thirds of the repository
# by 2026-12. The file lives as the one asset of the GitHub release
# "page-assets" instead, and .github/workflows/pages.yml downloads it
# into the page before every deploy.
#
# The tracked explainer.mp4.sha256 (written by make_explainer.sh) names
# the video a commit expects. The deploy checks the download against it.
# So the order for a new cut is: make_explainer.sh, make_captions.py,
# this script, then commit and push. A push before the upload fails the
# deploy and leaves the live page as it was.
#
# Needs the gh CLI, logged in with write access to the repository.

set -euo pipefail

TAG="page-assets"
DIR="project-page/static/videos"

if [[ ! -f "$DIR/explainer.mp4" ]]; then
    echo "not found: $DIR/explainer.mp4 (run make_explainer.sh first)" >&2
    exit 1
fi
(cd "$DIR" && sha256sum -c explainer.mp4.sha256)

if ! gh release view "$TAG" >/dev/null 2>&1; then
    gh release create "$TAG" --latest=false \
        --title "Project page assets" \
        --notes "Storage for the project page's explainer video, which is too large to version in git. Not a software release. What the video contains and under which terms: project-page/THIRD_PARTY_NOTICES.md."
fi
gh release upload "$TAG" "$DIR/explainer.mp4" --clobber
gh release view "$TAG" --json assets --jq '.assets[] | "\(.name): \(.size) bytes"'
