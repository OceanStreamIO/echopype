# Fork only (upstream echopype has no Makefile): release targets for oceanstream-echopype.
# scripts/release.py is the same file in oceanstream-cli; keep the two copies identical.

.PHONY: help release-status release-prepare release-publish

help:
	@echo "Release targets (scripts/release.py; each asks for what it needs, defaults in brackets):"
	@echo "  release-status   - Last tag, PyPI, origin and upstream state; what to run next"
	@echo "  release-prepare  - New version: optional UPSTREAM_STATUS.md edit, build check, tag (local)"
	@echo "  release-publish  - Build from the tag, push oceanstream-integration and the tag, upload to PyPI"

release-status:
	@python3 scripts/release.py status

release-prepare:
	@python3 scripts/release.py prepare

release-publish:
	@python3 scripts/release.py publish
