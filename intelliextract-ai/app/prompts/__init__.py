"""Public exports for IntelliExtract AI prompt templates and security utilities."""

from app.prompts.base_prompt import (
    CORE_SECURITY_AND_EXTRACTION_RULES,
    DOCUMENT_END_TAG,
    DOCUMENT_START_TAG,
    FewShotExample,
    PromptBundle,
    build_dynamic_extraction_prompt,
    build_system_instruction,
    format_few_shot_examples,
    sanitize_untrusted_text,
    wrap_untrusted_document,
)
from app.prompts.resume_prompt import (
    RESUME_FEW_SHOT_EXAMPLES,
    RESUME_SYSTEM_INSTRUCTION,
    build_resume_prompt,
)

__all__ = [
    "CORE_SECURITY_AND_EXTRACTION_RULES",
    "DOCUMENT_END_TAG",
    "DOCUMENT_START_TAG",
    "FewShotExample",
    "PromptBundle",
    "RESUME_FEW_SHOT_EXAMPLES",
    "RESUME_SYSTEM_INSTRUCTION",
    "build_dynamic_extraction_prompt",
    "build_resume_prompt",
    "build_system_instruction",
    "format_few_shot_examples",
    "sanitize_untrusted_text",
    "wrap_untrusted_document",
]
