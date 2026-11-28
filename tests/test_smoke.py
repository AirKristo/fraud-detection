import sys

import src

MINIMUM_PYTHON = (3, 13)


def test_package_imports():
    assert src.__doc__ is not None


def test_python_version_is_supported():
    assert sys.version_info >= MINIMUM_PYTHON
