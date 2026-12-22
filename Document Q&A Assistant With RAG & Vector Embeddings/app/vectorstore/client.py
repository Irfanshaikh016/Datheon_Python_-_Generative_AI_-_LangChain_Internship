"""ChromaDB persistent client lifecycle and disk persistence management."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings

from app.core.logging import get_logger
from app.vectorstore.exceptions import VectorStoreInitializationError

logger = get_logger("vectorstore.client")


class ChromaClientManager:
    """Manages initialization, reuse, reopening, and shutdown of persistent ChromaDB clients."""

    def __init__(self, persist_directory: str | Path) -> None:
        raw_path = Path(persist_directory).expanduser()
        if not str(raw_path).strip():
            raise VectorStoreInitializationError("persist_directory cannot be empty.")

        self.persist_directory: Path = raw_path.resolve()
        self._client: ClientAPI | None = None

    @property
    def is_initialized(self) -> bool:
        """Return True if an active ChromaDB client is currently open."""
        return self._client is not None

    def get_client(self) -> ClientAPI:
        """Return the active persistent ChromaDB client, initializing/reopening if needed."""
        if self._client is not None:
            return self._client

        if self.persist_directory.exists() and not self.persist_directory.is_dir():
            raise VectorStoreInitializationError(
                f"ChromaDB persist path '{self.persist_directory}' exists and is not a directory."
            )

        reopening = (self.persist_directory / "chroma.sqlite3").exists()

        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            chroma_settings = ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=False,
            )
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=chroma_settings,
            )
            # Verify database responsiveness immediately.
            self._client.heartbeat()
        except Exception as exc:
            self._client = None
            raise VectorStoreInitializationError(
                f"Failed to initialize persistent ChromaDB at '{self.persist_directory}': {exc}"
            ) from exc

        logger.info(
            "%s persistent ChromaDB client (directory=%s).",
            "Reopened" if reopening else "Initialized",
            self.persist_directory.name,
        )
        return self._client

    def close(self) -> None:
        """Release the underlying ChromaDB system handle so storage can be cleanly reopened."""
        if self._client is None:
            return

        client = self._client
        self._client = None
        try:
            system = getattr(client, "_system", None)
            if system is not None and hasattr(system, "stop"):
                system.stop()
            identifier = getattr(client, "_identifier", None)
            if identifier and identifier in SharedSystemClient._identifier_to_system:
                SharedSystemClient._identifier_to_system.pop(identifier, None)
                SharedSystemClient._identifier_to_refcount.pop(identifier, None)
        except Exception as exc:  # pragma: no cover - defensive cleanup
            logger.warning("Non-fatal error while closing ChromaDB client: %s", exc)
