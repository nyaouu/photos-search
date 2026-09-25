"""Image sources: local folders and public Google Drive links.

The cross-module contracts (Protocols, frozen dataclasses, enums, constants, exceptions) live in
``photos_search.sources.base`` (docs/drive/DESIGN.md, ADR-024). This package ``__init__`` imports
nothing on purpose: ``sources.drive*`` modules depend on ``httpx`` and must only be imported when a
Drive source is actually used, so local-only runs never load them.
"""
