#!/usr/bin/env bash
# Runs the full OmniBrain test suite.
# Uses the stdlib `unittest` runner (not pytest) because this project's
# offline dependency set (requirements-offline.txt) deliberately has no
# package-index access to install pytest in the sandbox this was built in.
# `pytest tests/` also works unmodified in an environment where pytest is
# installed, since these are plain unittest.TestCase classes.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest discover -s tests -v
