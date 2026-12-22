"""Comprehensive FastAPI integration tests for Phase 8 endpoints and concurrency."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.api.dependencies import (
    get_embedding_service,
    get_rag_service,
    get_vectorstore_service,
)
from app.core.config import Settings
from app.embeddings import GeminiEmbeddingService
from app.main import create_app
from app.rag import GeminiAnswerGenerator, RAGConfig, RAGService
from app.retrieval import SemanticRetrievalService
from app.schemas.rag import INSUFFICIENT_EVIDENCE_ANSWER
from app.vectorstore import VectorPersistenceError


class _APIMockEmbeddings(Embeddings):
    """Deterministic 4D topic embedder for API integration tests."""

    _TOPICS: tuple[tuple[str, ...], ...] = (
        ("vacation", "leave", "pto", "annual", "days", "policy"),
        ("kubernetes", "deployment", "pod", "replica", "cluster"),
        ("postgres", "database", "migration", "sql"),
        ("invoice", "billing", "payment", "vat"),
    )

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(sum(1 for kw in kws if kw in lowered)) for kws in self._TOPICS]
        if sum(vec) == 0.0:
            return [0.05, 0.05, 0.05, 0.05]
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class _APIScriptedChatModel(BaseChatModel):
    """Deterministic BaseChatModel mock for FastAPI /query tests."""

    handler: Callable[[list[BaseMessage]], Any]

    @property
    def _llm_type(self) -> str:
        return "api-scripted-mock-gemini"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.handler(list(messages))
        content = json.dumps(out) if isinstance(out, dict) else str(out)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _extract_first_chunk_id(messages: list[BaseMessage]) -> str:
    human = str(messages[1].content)
    marker = '[CHUNK id="'
    start = human.index(marker) + len(marker)
    end = human.index('"', start)
    return human[start:end]


def _build_test_app(
    tmp_path: Path,
    *,
    api_key: str | None = "AIzaSyFastAPITestKey1234567890",
    max_file_size_bytes: int = 1024 * 1024,
    chat_handler: Callable[[list[BaseMessage]], Any] | None = None,
    embeddings_client: Embeddings | None = None,
):
    settings = Settings(
        _env_file=None,
        gemini_api_key=api_key,
        chroma_persist_directory=tmp_path / "chroma_api_db",
        chroma_collection_name="api_docs",
        max_file_size_bytes=max_file_size_bytes,
        rag_max_retries=1,
        embedding_max_retries=1,
    )
    app = create_app(settings=settings)

    embed_client = embeddings_client or _APIMockEmbeddings()
    if api_key is not None:
        embed_svc = GeminiEmbeddingService(settings=settings, embeddings_client=embed_client)
        app.dependency_overrides[get_embedding_service] = lambda: embed_svc

    default_handler = chat_handler or (
        lambda msgs: {
            "answer": "Grounded answer from uploaded context.",
            "cited_chunk_ids": [_extract_first_chunk_id(msgs)],
            "insufficient_evidence": False,
        }
    )

    if api_key is not None:
        def _override_rag() -> RAGService:
            vs = app.state.services.vectorstore
            ret = SemanticRetrievalService.from_services(
                embedding_service=embed_svc,
                vectorstore_service=vs,
                settings=settings,
            )
            gen = GeminiAnswerGenerator(
                settings=settings,
                config=RAGConfig.from_settings(settings).model_copy(
                    update={"retry_base_delay_seconds": 0.0}
                ),
                chat_model=_APIScriptedChatModel(handler=default_handler),
                sleep_fn=lambda _: None,
            )
            return RAGService(
                retrieval_service=ret,
                answer_generator=gen,
                settings=settings,
            )

        app.dependency_overrides[get_rag_service] = _override_rag

    return app, settings


# ---------------------------------------------------------------------------
# Health & service availability
# ---------------------------------------------------------------------------


def test_api_health_endpoint_reports_service_availability(tmp_path: Path) -> None:
    """GET /health must report healthy/degraded and service readiness without secrets."""
    app_no_key, _ = _build_test_app(tmp_path / "no_key", api_key=None)
    with TestClient(app_no_key) as client:
        res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "degraded"
    assert body["checks"]["gemini_api_key"] == "missing"
    assert body["checks"]["vector_store"] == "not_initialized"
    assert body["checks"]["services"]["document_loader"] == "ready"
    assert body["checks"]["services"]["rag_pipeline"] == "unavailable"

    secret = "AIzaSyHealthSecretCheck123456789"
    app_ok, _ = _build_test_app(tmp_path / "with_key", api_key=secret)
    with TestClient(app_ok) as client:
        res_ok = client.get("/health")
    assert res_ok.status_code == 200
    assert secret not in res_ok.text
    ok_body = res_ok.json()
    assert ok_body["status"] == "healthy"
    assert ok_body["checks"]["gemini_api_key"] == "configured"
    assert ok_body["checks"]["services"]["embeddings"] == "ready"
    assert ok_body["checks"]["services"]["rag_pipeline"] == "ready"


# ---------------------------------------------------------------------------
# Upload validation, indexing, listing, deletion, & temp cleanup
# ---------------------------------------------------------------------------


def test_upload_valid_pdf_and_txt_and_list_and_delete(tmp_path: Path) -> None:
    """Upload PDF + TXT -> 201, list metadata -> 200, delete one -> 200, delete missing -> 404."""
    app, _ = _build_test_app(tmp_path)
    pdf_bytes = _build_pdf_bytes(["Annual vacation leave policy gives 20 PTO days."])
    txt_bytes = b"Kubernetes deployment runs 3 pod replicas in cluster."

    with TestClient(app) as client:
        upload_res = client.post(
            "/documents/upload",
            files=[
                ("files", ("policy.pdf", pdf_bytes, "application/pdf")),
                ("files", ("k8s.txt", txt_bytes, "text/plain")),
            ],
        )
        assert upload_res.status_code == 201
        up = upload_res.json()
        assert up["total_files_processed"] == 2
        assert up["total_chunks_indexed"] == 2
        assert len(up["documents"]) == 2
        assert {d["source_filename"] for d in up["documents"]} == {"policy.pdf", "k8s.txt"}

        # List documents (metadata only, no raw page_content)
        list_res = client.get("/documents")
        assert list_res.status_code == 200
        listed = list_res.json()
        assert listed["total_documents"] == 2
        assert listed["total_chunks"] == 2
        assert "Annual vacation leave" not in list_res.text
        assert "Kubernetes deployment" not in list_res.text

        doc_ids = {d["source_filename"]: d["document_id"] for d in listed["documents"]}

        # Delete policy.pdf only; k8s.txt must remain intact
        del_res = client.delete(f"/documents/{doc_ids['policy.pdf']}")
        assert del_res.status_code == 200
        del_body = del_res.json()
        assert del_body["deleted"] is True
        assert del_body["deleted_chunk_count"] == 1

        after_list = client.get("/documents").json()
        assert after_list["total_documents"] == 1
        assert after_list["documents"][0]["source_filename"] == "k8s.txt"

        # Nonexistent document deletion -> 404
        missing_del = client.delete("/documents/nonexistent-doc-id")
        assert missing_del.status_code == 404
        assert missing_del.json()["error_code"] == "DOCUMENT_NOT_FOUND"


def test_upload_rejects_invalid_extension_empty_oversized_and_malformed_pdf(
    tmp_path: Path,
) -> None:
    """Upload endpoint must return 415, 400, 413 cleanly and leave zero temp directories."""
    app, _ = _build_test_app(tmp_path, max_file_size_bytes=512)

    with TestClient(app) as client:
        # 1. Invalid extension -> 415
        bad_ext = client.post(
            "/documents/upload",
            files=[("files", ("notes.docx", b"fake docx", "application/octet-stream"))],
        )
        assert bad_ext.status_code == 415
        assert bad_ext.json()["error_code"] == "UNSUPPORTED_FILE_FORMAT"

        # 2. Empty file (0 bytes) -> 400
        empty_up = client.post(
            "/documents/upload",
            files=[("files", ("empty.txt", b"", "text/plain"))],
        )
        assert empty_up.status_code == 400
        assert empty_up.json()["error_code"] == "INVALID_DOCUMENT"

        # 3. Oversized file (>512 bytes) -> 413
        oversized = client.post(
            "/documents/upload",
            files=[("files", ("big.txt", b"A" * 600, "text/plain"))],
        )
        assert oversized.status_code == 413
        assert oversized.json()["error_code"] == "FILE_TOO_LARGE"

        # 4. Malformed PDF (invalid header / fake PDF) -> 400
        malformed_pdf = client.post(
            "/documents/upload",
            files=[("files", ("evil.pdf", b"<html>not a pdf</html>", "application/pdf"))],
        )
        assert malformed_pdf.status_code == 400
        assert malformed_pdf.json()["error_code"] == "INVALID_DOCUMENT"

    # Verify temporary upload directories were cleaned up completely
    leftover_dirs = list(Path(tempfile.gettempdir()).glob("rag_doc_qa_uploads_*"))
    assert leftover_dirs == []


def test_temp_directory_cleaned_after_successful_upload(tmp_path: Path) -> None:
    """Successful uploads must clean up temporary staging directories immediately."""
    app, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        res = client.post(
            "/documents/upload",
            files=[("files", ("clean.txt", b"Postgres SQL migration note.", "text/plain"))],
        )
        assert res.status_code == 201

    assert list(Path(tempfile.gettempdir()).glob("rag_doc_qa_uploads_*")) == []


# ---------------------------------------------------------------------------
# Query endpoint, filtering, validation, & error mapping
# ---------------------------------------------------------------------------


def test_query_with_no_indexed_documents_and_valid_question(tmp_path: Path) -> None:
    """POST /query handles empty index gracefully and answers grounded questions after upload."""
    app, _ = _build_test_app(tmp_path)

    with TestClient(app) as client:
        # 1. Query before any documents are uploaded -> 200 insufficient_evidence=True
        empty_q = client.post("/query", json={"question": "What is the vacation policy?"})
        assert empty_q.status_code == 200
        empty_body = empty_q.json()
        assert empty_body["insufficient_evidence"] is True
        assert empty_body["retrieval_count"] == 0
        assert empty_body["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert empty_body["citations"] == []

        # 2. Upload two documents
        up = client.post(
            "/documents/upload",
            files=[
                (
                    "files",
                    (
                        "hr.pdf",
                        _build_pdf_bytes(["Employees get 20 annual vacation PTO days."]),
                        "application/pdf",
                    ),
                ),
                (
                    "files",
                    ("infra.txt", b"Kubernetes cluster deploys pod containers.", "text/plain"),
                ),
            ],
        )
        assert up.status_code == 201
        doc_ids = {d["source_filename"]: d["document_id"] for d in up.json()["documents"]}

        # 3. Valid unfiltered query -> 200 with citation
        q_res = client.post("/query", json={"question": "How many vacation PTO days?"})
        assert q_res.status_code == 200
        q_body = q_res.json()
        assert q_body["insufficient_evidence"] is False
        assert q_body["retrieval_count"] == 2
        assert q_body["citations"][0]["source_filename"] == "hr.pdf"
        assert q_body["citations"][0]["page_number"] == 1

        # 4. Restricted to infra.txt document_id only
        scoped_res = client.post(
            "/query",
            json={
                "question": "What is deployed?",
                "document_ids": [doc_ids["infra.txt"]],
            },
        )
        assert scoped_res.status_code == 200
        scoped_body = scoped_res.json()
        assert scoped_body["retrieval_count"] == 1
        assert scoped_body["citations"][0]["source_filename"] == "infra.txt"


def test_query_empty_question_and_invalid_payloads(tmp_path: Path) -> None:
    """Empty questions return 400; schema-invalid payloads return 422."""
    app, _ = _build_test_app(tmp_path)

    with TestClient(app) as client:
        empty_q = client.post("/query", json={"question": "   "})
        assert empty_q.status_code == 400
        assert empty_q.json()["error_code"] == "INVALID_QUERY_REQUEST"

        bad_payload = client.post("/query", json={"unknown_field": "x"})
        assert bad_payload.status_code == 422
        assert bad_payload.json()["error_code"] == "VALIDATION_ERROR"

        bad_top_k = client.post("/query", json={"question": "hi", "top_k": 0})
        assert bad_top_k.status_code == 422

        bad_filter = client.post("/query", json={"question": "hi", "document_ids": []})
        assert bad_filter.status_code == 400


def test_api_gemini_auth_rate_limit_and_vectorstore_failures(tmp_path: Path) -> None:
    """Upstream auth, rate-limit, and DB errors must map cleanly to 503/429 without leaking secrets."""
    secret = "AIzaSySecretMustNotLeakInHTTPError999"

    # 1. Auth failure (401 upstream) -> 503
    app_auth, _ = _build_test_app(
        tmp_path / "auth_fail",
        api_key=secret,
        chat_handler=lambda _m: (_ for _ in ()).throw(
            ClientError(401, {"error": {"code": 401, "status": "UNAUTHENTICATED"}})
        ),
    )
    with TestClient(app_auth) as client:
        client.post(
            "/documents/upload",
            files=[("files", ("doc.txt", b"Postgres migration text.", "text/plain"))],
        )
        res_auth = client.post("/query", json={"question": "postgres migration"})
        assert res_auth.status_code == 503
        assert res_auth.json()["error_code"] == "UPSTREAM_AUTH_FAILED"
        assert secret not in res_auth.text

    # 2. Rate limit failure (429 upstream) -> 429
    app_rl, _ = _build_test_app(
        tmp_path / "rate_limit",
        api_key=secret,
        chat_handler=lambda _m: (_ for _ in ()).throw(
            ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
        ),
    )
    with TestClient(app_rl) as client:
        client.post(
            "/documents/upload",
            files=[("files", ("doc.txt", b"Postgres migration text.", "text/plain"))],
        )
        res_rl = client.post("/query", json={"question": "postgres migration"})
        assert res_rl.status_code == 429
        assert res_rl.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
        assert secret not in res_rl.text

    # 3. Vector database failure -> 503
    app_db, _ = _build_test_app(tmp_path / "db_fail", api_key=secret)

    class _BrokenVectorStore:
        config = app_db.state.services.vectorstore.config

        def list_documents(self):
            raise VectorPersistenceError("Simulated SQLite I/O error")

    app_db.dependency_overrides[get_vectorstore_service] = lambda: _BrokenVectorStore()
    with TestClient(app_db) as client:
        res_db = client.get("/documents")
        assert res_db.status_code == 503
        assert res_db.json()["error_code"] == "VECTOR_STORE_UNAVAILABLE"


def test_missing_api_key_returns_503_and_unexpected_error_returns_500(
    tmp_path: Path,
) -> None:
    """Missing API key maps to 503 on upload/query; unexpected errors map safely to 500."""
    app_no_key, _ = _build_test_app(tmp_path / "no_key_503", api_key=None)
    with TestClient(app_no_key) as client:
        up_res = client.post(
            "/documents/upload",
            files=[("files", ("doc.txt", b"Valid text.", "text/plain"))],
        )
        assert up_res.status_code == 503
        assert up_res.json()["error_code"] == "EMBEDDING_SERVICE_UNCONFIGURED"

        q_res = client.post("/query", json={"question": "Any question?"})
        assert q_res.status_code == 503
        assert q_res.json()["error_code"] == "EMBEDDING_SERVICE_UNCONFIGURED"

    app_500, _ = _build_test_app(tmp_path / "err_500")

    class _ExplodingVectorStore:
        config = app_500.state.services.vectorstore.config

        def list_documents(self):
            raise RuntimeError("secret-internal-trace-detail-do-not-expose")

    app_500.dependency_overrides[get_vectorstore_service] = lambda: _ExplodingVectorStore()
    with TestClient(app_500, raise_server_exceptions=False) as client:
        res_500 = client.get("/documents")
        assert res_500.status_code == 500
        body = res_500.json()
        assert body["error_code"] == "INTERNAL_SERVER_ERROR"
        assert "secret-internal-trace-detail" not in res_500.text


# ---------------------------------------------------------------------------
# Concurrency safety
# ---------------------------------------------------------------------------


def test_concurrent_uploads_listings_and_queries_remain_consistent(tmp_path: Path) -> None:
    """Concurrent uploads, listings, and queries must succeed without SQLite lock errors."""
    app, _ = _build_test_app(tmp_path)

    with TestClient(app) as client:
        def _upload_one(idx: int) -> int:
            res = client.post(
                "/documents/upload",
                files=[
                    (
                        "files",
                        (
                            f"concurrent_{idx}.txt",
                            f"Document {idx} covers kubernetes pod scaling and postgres.".encode(
                                "utf-8"
                            ),
                            "text/plain",
                        ),
                    )
                ],
            )
            return res.status_code

        def _list_docs(_: int) -> int:
            return client.get("/documents").status_code

        def _query_docs(_: int) -> int:
            return client.post("/query", json={"question": "kubernetes pod scaling"}).status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            upload_futures = [pool.submit(_upload_one, i) for i in range(4)]
            list_futures = [pool.submit(_list_docs, i) for i in range(4)]
            query_futures = [pool.submit(_query_docs, i) for i in range(4)]

            assert all(f.result() == 201 for f in upload_futures)
            assert all(f.result() == 200 for f in list_futures)
            assert all(f.result() == 200 for f in query_futures)

        final_list = client.get("/documents").json()
        assert final_list["total_documents"] == 4
        assert final_list["total_chunks"] == 4
