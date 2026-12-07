"""Shared constants and errors for the preprocessing CLI."""

IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640


class PreprocessError(Exception):
    """A hard error; the CLI prints it and exits 1."""
