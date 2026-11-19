#!/usr/bin/env bash
#
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Deploys the contents of docs/ to the root of the gh-pages branch.
#
# The deployed content is taken from a *committed* ref (default: main), not
# from the working tree, so every deployment maps to a known source commit.
# The gh-pages commit is built with git plumbing commands: the current
# checkout, index and working tree are never touched, so the script can run
# from any branch, including with uncommitted changes.
#
# Usage: scripts/deploy-docs.sh [options]
#
#   -r, --ref REF        Source ref to deploy docs/ from (default: main)
#   -R, --remote NAME    Remote to push to (default: origin)
#   -n, --dry-run        Build the gh-pages commit but do not push it
#   -f, --force          Deploy even if REF differs from REMOTE/REF
#   -h, --help           Show this help

set -euo pipefail

SOURCE_REF="main"
REMOTE="origin"
DOCS_DIR="docs"
PAGES_BRANCH="gh-pages"
DRY_RUN=0
FORCE=0

usage() {
  sed -n '25,32s/^# \{0,1\}//p' "$0"
}

die() {
  echo "error: $*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -r|--ref)     [[ $# -ge 2 ]] || die "$1 requires an argument"; SOURCE_REF="$2"; shift 2 ;;
    -R|--remote)  [[ $# -ge 2 ]] || die "$1 requires an argument"; REMOTE="$2"; shift 2 ;;
    -n|--dry-run) DRY_RUN=1; shift ;;
    -f|--force)   FORCE=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            usage >&2; die "unknown option: $1" ;;
  esac
done

cd "$(git rev-parse --show-toplevel)"

git remote get-url "$REMOTE" > /dev/null 2>&1 || die "unknown remote '$REMOTE'"

echo "Fetching from '$REMOTE'..."
git fetch --quiet "$REMOTE"

SOURCE_COMMIT="$(git rev-parse --verify --quiet "$SOURCE_REF^{commit}")" \
  || die "unknown ref '$SOURCE_REF'"
SOURCE_SHORT="$(git rev-parse --short "$SOURCE_COMMIT")"

# Guard against deploying local commits that were never pushed (or a stale
# local branch): the site should match what is published on the remote.
if REMOTE_SOURCE="$(git rev-parse --verify --quiet "refs/remotes/$REMOTE/$SOURCE_REF^{commit}")"; then
  if [[ "$REMOTE_SOURCE" != "$SOURCE_COMMIT" && $FORCE -eq 0 ]]; then
    die "'$SOURCE_REF' ($SOURCE_SHORT) differs from '$REMOTE/$SOURCE_REF'" \
        "($(git rev-parse --short "$REMOTE_SOURCE")). Push/pull first or use --force."
  fi
fi

# Warn (but do not fail) when docs/ has uncommitted changes, since they will
# not be part of the deployment.
if [[ -n "$(git status --porcelain -- "$DOCS_DIR" 2> /dev/null)" ]]; then
  echo "warning: '$DOCS_DIR/' has uncommitted changes; they will NOT be deployed." >&2
fi

DOCS_TREE="$(git rev-parse --verify --quiet "$SOURCE_COMMIT:$DOCS_DIR")" \
  || die "'$DOCS_DIR/' does not exist in '$SOURCE_REF'"

# Build the site tree: docs/ contents at the root, plus an empty .nojekyll so
# GitHub Pages serves the files verbatim instead of running them through
# Jekyll (which drops files and directories starting with '_' or '.').
TMP_INDEX="$(mktemp "${TMPDIR:-/tmp}/deploy-docs-index.XXXXXX")"
trap 'rm -f "$TMP_INDEX"' EXIT
export GIT_INDEX_FILE="$TMP_INDEX"
git read-tree "$DOCS_TREE"
NOJEKYLL_BLOB="$(git hash-object -w --stdin < /dev/null)"
git update-index --add --cacheinfo "100644,$NOJEKYLL_BLOB,.nojekyll"
SITE_TREE="$(git write-tree)"
unset GIT_INDEX_FILE

# Parent the new commit on the remote gh-pages branch so the push is always a
# fast-forward and the deployment history is preserved.
PARENT_ARGS=()
PARENT_COMMIT=""
if PARENT_COMMIT="$(git rev-parse --verify --quiet "refs/remotes/$REMOTE/$PAGES_BRANCH^{commit}")"; then
  PARENT_ARGS=(-p "$PARENT_COMMIT")
  if [[ "$(git rev-parse "$PARENT_COMMIT^{tree}")" == "$SITE_TREE" ]]; then
    echo "'$REMOTE/$PAGES_BRANCH' is already up to date with '$SOURCE_REF:$DOCS_DIR' ($SOURCE_SHORT)."
    exit 0
  fi
else
  echo "'$REMOTE/$PAGES_BRANCH' does not exist; it will be created."
fi

DEPLOY_COMMIT="$(git commit-tree "$SITE_TREE" ${PARENT_ARGS[@]+"${PARENT_ARGS[@]}"} \
  -m "Deploy $DOCS_DIR/ from $SOURCE_REF@$SOURCE_SHORT" \
  -m "Source commit: $SOURCE_COMMIT")"

echo "Built $PAGES_BRANCH commit $(git rev-parse --short "$DEPLOY_COMMIT"):"
if [[ -n "$PARENT_COMMIT" ]]; then
  git --no-pager diff --stat "$PARENT_COMMIT" "$DEPLOY_COMMIT"
else
  git --no-pager ls-tree -r --name-only "$DEPLOY_COMMIT" | sed 's/^/  /'
fi

if [[ $DRY_RUN -eq 1 ]]; then
  echo "Dry run: not pushing. Inspect with: git show --stat $DEPLOY_COMMIT"
  exit 0
fi

# Push the exact commit to the remote branch. --force-with-lease (pinned to the
# parent we built on) rejects the push if someone updated gh-pages meanwhile;
# when the branch does not exist yet, the empty lease requires it to be absent.
git push --force-with-lease="refs/heads/$PAGES_BRANCH:$PARENT_COMMIT" \
  "$REMOTE" "$DEPLOY_COMMIT:refs/heads/$PAGES_BRANCH"

# Keep the local gh-pages branch in sync, unless it is checked out somewhere
# (moving a checked-out branch would desync that worktree's index and files).
if git worktree list --porcelain | grep -qx "branch refs/heads/$PAGES_BRANCH"; then
  echo "note: local '$PAGES_BRANCH' is checked out; not updating it." \
       "Run 'git merge --ff-only $REMOTE/$PAGES_BRANCH' there to sync." >&2
else
  git update-ref "refs/heads/$PAGES_BRANCH" "$DEPLOY_COMMIT"
fi

URL="$(git remote get-url "$REMOTE")"
if [[ "$URL" =~ github\.com[:/]([^/]+)/([^/]+)$ ]]; then
  OWNER="$(echo "${BASH_REMATCH[1]}" | tr '[:upper:]' '[:lower:]')"
  REPO="${BASH_REMATCH[2]%.git}"
  echo "Deployed. Site: https://$OWNER.github.io/$REPO/ (may take a minute to update)."
else
  echo "Deployed."
fi
