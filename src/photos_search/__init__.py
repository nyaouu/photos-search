"""photos-search: local, offline, face-based photo finder."""

__version__ = "0.1.0"


def main() -> None:
    """Console entry point (``photos-search``)."""
    from photos_search.cli import app

    app()
