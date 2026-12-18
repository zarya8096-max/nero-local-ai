pub mod accounting_guard;
pub mod iran_validators;
pub mod persian_fast;
pub mod simd_img;

pub use accounting_guard::{
    audit_llm_accounting_response, edition_system_prompt, verify_double_entry_journal,
    FormalAuditReport, JournalLineCheck, JournalVerificationResult,
};
pub use iran_validators::{
    validate_iranian_card, validate_iranian_legal_id, validate_iranian_national_code,
    validate_iranian_sheba, verify_invoice_ocr_math, ChecksumReport, InvoiceLineItem,
    InvoiceMathVerification,
};
pub use persian_fast::{
    extract_jalali_date, fast_parse_normalized, fast_parse_persian_financial_text,
    normalize_persian_digits, FastReceiptExtraction,
};
pub use simd_img::{
    active_simd_backend, auto_crop_receipt_margins, compute_sharpness_score,
    enhance_receipt_batch_parallel, enhance_receipt_image_bytes, flat_field_shadow_normalize,
    run_heavy_simd_vision_benchmark, run_simd_benchmark, unsharp_mask_3x3, ImageEnhanceReport,
    SimdBenchmarkResult,
};
