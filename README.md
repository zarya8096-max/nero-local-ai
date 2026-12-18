<div dir="rtl" align="right">

# ⚡ نِرو AI محلی | Nero Local AI (`v1.0.0`)

**موتور واحد، آفلاین و فوق‌سریع هوش مصنوعی حسابداری ایران و Vision OCR (ساخته‌شده با Rust + کرنل‌های سخت‌افزاری AVX2/NEON SIMD + ارکستراتور اسمبلی‌محور `llama.cpp` GGML) برای هر ۴ اپلیکیشن [خانواده نِرو حساب](https://github.com/zarya8096-max/nero-hesab)**

[![Build Windows AVX2](https://github.com/zarya8096-max/nero-local-ai/actions/workflows/ci-release.yml/badge.svg)](https://github.com/zarya8096-max/nero-local-ai/actions/workflows/ci-release.yml)
[![Latest Release](https://img.shields.io/github/v/release/zarya8096-max/nero-local-ai?label=%D8%AF%D8%A7%D9%86%D9%84%D9%88%D8%AF%20%D9%88%DB%8C%D9%86%D8%AF%D9%88%D8%B2%20AVX2&color=06b6d4)](https://github.com/zarya8096-max/nero-local-ai/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-indigo.svg)](LICENSE)

---

## 🧠 چرا این معماری بهترین انتخاب برای هوش مصنوعی و OCR محلی حسابداری ایران است؟

1. **سرعت در سطح اسمبلی و سخت‌افزار (`SIMD AVX2/NEON` + `llama.cpp GGML`):**
   - کرنل‌های پردازش تصویر بومی در `crates/nero-simd-ocr` با دستورالعمل‌های واقعی **`x86_64 AVX2 256-bit`** (روی ویندوز) و **`aarch64 NEON 128-bit`** (روی ARM) عکس‌های تار، چروکیده و کم‌نور رسیدهای کارتخوان و فاکتورهای ایرانی را در چند میلی‌ثانیه با الگوریتم Otsu حافظِ نقطه‌های فارسی شفاف‌سازی می‌کنند.
   - استنتاج مدل‌های زبانی و بینایی روی کرنل‌های اسمبلی بهینه‌شده **`llama.cpp` (`AVX2` / `AVX-512` / `CUDA` / `Vulkan`)** یا از طریق **پل خودکار Ollama** اجرا می‌شود.
2. **بهترین مدل‌های متن‌باز ۲۰۲۶ (روتر هوشمند دو-مدله):**
   - **حسابداری فارسی، ریاضیات و فراخوانی ابزار MCP:** خانواده **`Qwen3`** (`Qwen3-4B` برای CPU، **`Qwen3-8B` پیشنهادی**، `Qwen3-14B` برای CFO) و **`Gemma-3-12B-IT`**.
   - **OCR تخصصی رسید، پیامک بانکی و فاکتور جدولی فارسی/عربی (RTL):** **`Qwen2.5-VL-7B-Instruct`** (و نسخه سبک `Qwen2.5-VL-3B`) پس از پیش‌پردازش SIMD.
3. **یک موتور محلی واحد برای هر ۴ اپلیکیشن نِرو حساب (روی `http://127.0.0.1:4790/v1`):**
   - به‌طور خودکار در هر ۴ اپلیکیشن **نِرو شخصی (`4781`)**، **نِرو فریلنس (`4780`)**، **نِرو بیزینس (`4782`)** و **نِرو شرکتی (`4783`)** به‌عنوان ارائه‌دهنده پیش‌فرض محلی شناخته می‌شود و متناسب با هر نسخه، سطح دانش استاندارد را تزریق می‌کند (ساده برای شخصی، ۴۴ استاندارد کامل سازمان حسابرسی + استاندارد ۴۳ و ۴۴ برای شرکتی).
4. **نگهبان قطعی تراز ۴۴ استاندارد حسابداری ایران (`POST /v1/accounting/verify-journal`):**
   - مانع از تولید سند ناتراز یا کد سرفصل نامعتبر توسط مدل زبانی می‌شود.

---

## 🚀 راه‌اندازی سریع روی ویندوز

1. فایل **`nero-local-ai.exe`** را از صفحه [Releases](https://github.com/zarya8096-max/nero-local-ai/releases/latest) دانلود و اجرا کنید.
2. داشبورد فارسی به‌صورت خودکار روی **`http://127.0.0.1:4790`** در دسترس است:
   - تشخیص خودکار CPU/AVX2/RAM/GPU
   - دانلود ۱-کلیکی فایل‌های GGUF از Hugging Face (یا استفاده خودکار از Ollama در صورت نصب بودن)
   - تست زنده OCR رسید/پیامک بانکی و چت حسابداری ۴۴ استاندارد
3. هر کدام از ۴ اپلیکیشن **نِرو حساب (`v3.2.0+`)** را باز کنید — ارائه‌دهنده **`نِرو AI محلی (127.0.0.1:4790)`** از پیش آماده اتصال است!

### ساخت مدل سفارشی در Ollama (اختیاری)
```bash
ollama create nero-accounting -f modelfiles/Modelfile.nero-accounting
ollama create nero-ocr -f modelfiles/Modelfile.nero-ocr
```

### آموزش اختصاصی LoRA و ساخت GGUF سفارشی
```bash
python3 training/finetune_nero_lora.py --base unsloth/Qwen3-8B-unsloth-bnb-4bit --quant q4_k_m
```

</div>
