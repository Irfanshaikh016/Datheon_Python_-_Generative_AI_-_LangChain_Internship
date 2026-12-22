"""FastAPI routes, request/response schemas, and HTTP error mapping for Resume analysis."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings, get_settings
from app.schemas.resume import ResumeData
from app.services.extraction_service import (
    ExtractionMetadata,
    ExtractionService,
    ResumeExtractionResult,
)
from app.services.gemini_service import (
    GeminiAuthenticationError,
    GeminiConfigurationError,
    GeminiInvalidRequestError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiServiceError,
    GeminiTimeoutError,
)
from app.utils.document_reader import (
    SUPPORTED_EXTENSIONS,
    CorruptedDocumentError,
    DocumentReadError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    sanitize_filename,
)
from app.utils.logger import get_logger, log_event, redact_text
from app.validators.validator import ExtractionValidationError, ValidationReport

API_VERSION = "1.0.0"
_CHUNK_SIZE_BYTES = 64 * 1024  # 64 KB streaming chunks for bounded memory reads

router = APIRouter()


class HealthResponse(BaseModel):
    """Public health check payload containing no sensitive configuration."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy"]
    app_name: str
    version: str


class TokenUsageResponse(BaseModel):
    """Non-sensitive token usage counts returned in extraction metadata."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class ExtractionMetadataResponse(BaseModel):
    """Safe operational metadata for an extraction response."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    model: str
    latency_ms: float
    attempts: int
    token_usage: TokenUsageResponse
    source_filename: Optional[str] = None
    source_file_type: str
    warnings: list[str] = Field(default_factory=list)


class ResumeExtractionResponse(BaseModel):
    """Structured API response for POST /extract/resume."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["resume"]
    data: ResumeData
    validation_report: ValidationReport
    metadata: ExtractionMetadataResponse


class ErrorDetail(BaseModel):
    """Structured error body returned on 4xx/5xx responses."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    request_id: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    """Consistent error envelope across all endpoints."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


def get_app_settings(request: Request) -> Settings:
    """Resolve Settings from app.state or fallback to cached settings."""
    settings = getattr(request.app.state, "settings", None)
    return settings if isinstance(settings, Settings) else get_settings()


def get_extraction_service(request: Request) -> ExtractionService:
    """Resolve reusable ExtractionService from app.state."""
    service = getattr(request.app.state, "extraction_service", None)
    if isinstance(service, ExtractionService):
        return service
    return ExtractionService(settings=get_app_settings(request))


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: Optional[Any] = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=redact_text(message),
            request_id=request_id,
            details=details,
        )
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _metadata_to_response(meta: ExtractionMetadata) -> ExtractionMetadataResponse:
    return ExtractionMetadataResponse(
        request_id=meta.request_id,
        model=meta.model,
        latency_ms=meta.latency_ms,
        attempts=meta.attempts,
        token_usage=TokenUsageResponse(
            prompt_tokens=meta.token_usage.prompt_tokens,
            output_tokens=meta.token_usage.output_tokens,
            total_tokens=meta.token_usage.total_tokens,
        ),
        source_filename=meta.source_filename,
        source_file_type=meta.source_file_type,
        warnings=meta.warnings,
    )


async def _read_upload_bounded(
    upload: UploadFile, max_upload_size_mb: int
) -> tuple[bytes, str]:
    """Validate extension and stream-read UploadFile without exceeding memory limits."""
    safe_name = sanitize_filename(upload.filename)
    if not safe_name:
        raise UnsupportedFileTypeError("Uploaded file must include a valid filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or 'none'}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    max_bytes = max_upload_size_mb * 1024 * 1024
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        raise FileTooLargeError(
            f"Uploaded file exceeds the maximum allowed limit of {max_upload_size_mb} MB."
        )

    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await upload.read(_CHUNK_SIZE_BYTES)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise FileTooLargeError(
                f"Uploaded file exceeds the maximum allowed limit of {max_upload_size_mb} MB."
            )
        chunks.append(chunk)

    return b"".join(chunks), safe_name


def _map_exception_to_response(
    exc: Exception, *, request_id: str, logger: logging.Logger
) -> JSONResponse:
    """Translate internal domain exceptions into safe, consistent HTTP responses."""
    if isinstance(exc, FileTooLargeError):
        return _error_response(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            code="FILE_TOO_LARGE",
            message=str(exc),
            request_id=request_id,
        )
    if isinstance(exc, UnsupportedFileTypeError):
        return _error_response(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            code="UNSUPPORTED_FILE_TYPE",
            message=str(exc),
            request_id=request_id,
        )
    if isinstance(
        exc, (EmptyDocumentError, CorruptedDocumentError, DocumentReadError)
    ):
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="INVALID_DOCUMENT",
            message=str(exc),
            request_id=request_id,
        )
    if isinstance(exc, ExtractionValidationError):
        sanitized_report = (
            exc.report.model_dump() if exc.report is not None else None
        )
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="VALIDATION_FAILED",
            message=str(exc),
            request_id=request_id,
            details={"validation_report": sanitized_report},
        )
    if isinstance(exc, GeminiRateLimitError):
        return _error_response(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="UPSTREAM_RATE_LIMITED",
            message="The AI extraction service is temporarily rate-limited. Please retry shortly.",
            request_id=request_id,
        )
    if isinstance(exc, GeminiResponseError):
        return _error_response(
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="INVALID_UPSTREAM_RESPONSE",
            message="The AI extraction service returned an invalid or unusable response.",
            request_id=request_id,
        )
    if isinstance(
        exc,
        (
            GeminiTimeoutError,
            GeminiConfigurationError,
            GeminiAuthenticationError,
            GeminiInvalidRequestError,
            GeminiServiceError,
        ),
    ):
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="UPSTREAM_SERVICE_UNAVAILABLE",
            message="The AI extraction service is temporarily unavailable.",
            request_id=request_id,
        )

    log_event(
        logger,
        logging.ERROR,
        "Unhandled exception in extraction route",
        request_id=request_id,
        error_type=type(exc).__name__,
    )
    return _error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected internal server error occurred.",
        request_id=request_id,
    )


async def _handle_resume_extraction(
    *,
    file: Optional[UploadFile],
    text: Optional[str],
    include_few_shot: bool,
    settings: Settings,
    service: ExtractionService,
) -> ResumeExtractionResponse | JSONResponse:
    """Validate single input, stream uploads safely, offload sync work, and map errors."""
    request_id = uuid.uuid4().hex[:12]
    logger = get_logger("intelliextract.api", level=settings.log_level)

    has_file = file is not None and bool(file.filename is not None and file.filename != "")
    has_text = text is not None and text != ""

    if has_file and has_text:
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="AMBIGUOUS_INPUT",
            message="Provide either 'file' or 'text', not both.",
            request_id=request_id,
        )
    if not has_file and not has_text:
        if file is not None and file.filename == "":
            return _error_response(
                status_code=status.HTTP_400_BAD_REQUEST,
                code="INVALID_INPUT",
                message="Uploaded file has an empty filename.",
                request_id=request_id,
            )
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="MISSING_INPUT",
            message="Provide either an uploaded 'file' (.txt, .pdf, .docx) or raw 'text'.",
            request_id=request_id,
        )

    log_event(
        logger,
        logging.INFO,
        "Received resume extraction API request",
        request_id=request_id,
        document_type="resume",
        input_mode="file" if has_file else "raw_text",
    )

    try:
        if has_file:
            assert file is not None
            raw_bytes, safe_name = await _read_upload_bounded(
                file, settings.max_upload_size_mb
            )
            result: ResumeExtractionResult = await run_in_threadpool(
                service.extract_resume_from_bytes,
                raw_bytes,
                filename=safe_name,
                include_few_shot=include_few_shot,
                request_id=request_id,
            )
        else:
            assert text is not None
            result = await run_in_threadpool(
                service.extract_resume_from_text,
                text,
                include_few_shot=include_few_shot,
                request_id=request_id,
            )
    except Exception as exc:
        return _map_exception_to_response(exc, request_id=request_id, logger=logger)
    finally:
        if file is not None:
            await file.close()

    return ResumeExtractionResponse(
        document_type="resume",
        data=result.data,
        validation_report=result.validation_report,
        metadata=_metadata_to_response(result.metadata),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health_check(
    settings: Settings = Depends(get_app_settings),
) -> HealthResponse:
    """Return service status without exposing secrets or calling Gemini."""
    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version=API_VERSION,
    )


@router.post(
    "/extract/resume",
    response_model=ResumeExtractionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid or missing input"},
        413: {"model": ErrorResponse, "description": "Upload exceeds size limit"},
        415: {"model": ErrorResponse, "description": "Unsupported file type"},
        422: {"model": ErrorResponse, "description": "Validation failure"},
        429: {"model": ErrorResponse, "description": "Upstream rate limit"},
        502: {"model": ErrorResponse, "description": "Invalid upstream AI response"},
        503: {"model": ErrorResponse, "description": "AI service unavailable"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    tags=["Resume Extraction"],
    summary="Extract structured JSON from a resume",
)
async def extract_resume(
    file: Optional[UploadFile] = File(
        default=None,
        description="Upload a resume file (.txt, .pdf, or .docx). Provide either file or text.",
    ),
    text: Optional[str] = Form(
        default=None,
        description="Raw resume text. Provide either file or text, not both.",
    ),
    include_few_shot: bool = Form(
        default=True,
        description="Include synthetic few-shot demonstrations in the Gemini prompt.",
    ),
    settings: Settings = Depends(get_app_settings),
    service: ExtractionService = Depends(get_extraction_service),
) -> ResumeExtractionResponse | JSONResponse:
    """Extract and validate structured resume fields from a document or raw text."""
    return await _handle_resume_extraction(
        file=file,
        text=text,
        include_few_shot=include_few_shot,
        settings=settings,
        service=service,
    )
