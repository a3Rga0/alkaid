"""Hatch build hook: bundle the built SPA into the wheel when it exists.

A static `force-include` of `frontend/dist` fails every build on a checkout
that has not built the SPA yet - `uv sync` included, because it installs the
project in editable mode. This hook adds the same include only when the
directory is there, so a fresh clone syncs cleanly, and a release build still
ships the UI as long as `npm run build` ran first.
"""

from __future__ import annotations

import os

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

FRONTEND_DIST = "frontend/dist"
"""The SPA build output, relative to the project root."""

PACKAGE_TARGET = "alkaid/_frontend"
"""Where the served app looks for it inside the installed package."""


class FrontendBundleHook(BuildHookInterface):
    """Add the built SPA to the wheel's forced includes when it exists."""

    PLUGIN_NAME = "frontend-bundle"

    def initialize(self, version: str, build_data: dict) -> None:
        if version == "editable":
            # An editable install imports from the source tree, so a copy of
            # the SPA in site-packages would never be read - the server
            # falls back to frontend/dist in the checkout. Skip it rather
            # than ship a dead copy into every development environment.
            return
        dist = os.path.join(self.root, *FRONTEND_DIST.split("/"))
        if not os.path.isdir(dist):
            return
        forced = dict(build_data.get("force_include") or {})
        forced[FRONTEND_DIST] = PACKAGE_TARGET
        build_data["force_include"] = forced
