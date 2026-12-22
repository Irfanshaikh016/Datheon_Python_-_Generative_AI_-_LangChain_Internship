"""Dependency verification tests for the Phase 1 technology stack."""

from __future__ import annotations

import importlib
import sys

import pydantic


def test_python_version_is_3_12() -> None:
    """Verify the runtime environment uses Python 3.12."""
    assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"


def test_pydantic_v2_installed() -> None:
    """Verify Pydantic V2 is active."""
    major_version = int(pydantic.__version__.split(".")[0])
    assert major_version == 2, f"Expected Pydantic v2, got {pydantic.__version__}"


def test_required_stack_packages_importable() -> None:
    """Verify all required stack packages can be imported cleanly."""
    required_modules = (
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic_settings",
        "dotenv",
        "google.genai",
        "langchain",
        "langchain_text_splitters",
        "langchain_google_genai",
        "langchain_chroma",
        "chromadb",
        "pypdf",
        "httpx",
        "pytest",
    )
    for module_name in required_modules:
        module = importlib.import_module(module_name)
        assert module is not None, f"Failed to import {module_name}"
