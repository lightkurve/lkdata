from __future__ import annotations

import importlib.metadata

import lkdata as m


def test_version() -> None:
    assert importlib.metadata.version("lkdata") == m.__version__
