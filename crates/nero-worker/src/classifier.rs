use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use nero_simd_ocr::normalize_persian_digits;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveAccount {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub currency: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveCategory {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub kind: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveAppCatalog {
    pub accounts: Vec<LiveAccount>,
    pub categories: Vec<LiveCategory>,
}

/// Pre-normalized catalog built ONCE per batch so classifying 50,000 items allocates almost nothing!
pub struct CompiledCatalog {
    pub accounts: Vec<(String, String, String, String, String)>, // (id, norm_name, norm_short, kind, currency)
    pub categories: Vec<(String, String, String)>,              // (id, norm_name, kind)
}

impl CompiledCatalog {
    pub fn compile(cat: &LiveAppCatalog) -> Self {
        let accounts = cat
            .accounts
            .iter()
            .map(|a| {
                let norm = normalize_fa_match(&a.name);
                let short = norm.replace("بانک ", "").trim().to_string();
                (a.id.clone(), norm, short, a.kind.clone(), a.currency.clone())
            })
            .collect();
        let categories = cat
            .categories
            .iter()
            .map(|c| (c.id.clone(), normalize_fa_match(&c.name), c.kind.clone()))
            .collect();
        Self { accounts, categories }
    }

    pub fn first_irt_account_id(&self) -> Option<String> {
        self.accounts
            .iter()
            .find(|(_, _, _, _, cur)| cur == "IRT" || cur.is_empty())
            .or_else(|| self.accounts.first())
            .map(|(id, _, _, _, _)| id.clone())
    }

    pub fn find_alt_irt_account_id(&self, exclude_id: Option<&str>) -> Option<String> {
        self.accounts
            .iter()
            .find(|(id, _, _, _, cur)| {
                Some(id.as_str()) != exclude_id && (cur == "IRT" || cur.is_empty())
            })
            .map(|(id, _, _, _, _)| id.clone())
    }

    pub fn match_account(&self, bank_name: Option<&str>, norm_raw: &str, kind: &str) -> Option<String> {
        if self.accounts.is_empty() {
            return None;
        }
        if let Some(bn) = bank_name {
            let b_norm = normalize_fa_match(bn);
            let short = b_norm.strip_prefix("بانک ").unwrap_or(&b_norm).trim();
            if !short.is_empty() {
                if let Some((id, _, _, _, _)) = self
                    .accounts
                    .iter()
                    .find(|(_, norm_name, _, _, _)| norm_name.contains(short))
                {
                    return Some(id.clone());
                }
            }
        }
        if let Some((id, _, _, _, _)) = self
            .accounts
            .iter()
            .find(|(_, norm_name, _, _, _)| !norm_name.is_empty() && norm_raw.contains(norm_name.as_str()))
        {
            return Some(id.clone());
        }
        if kind != "transfer" && norm_raw.contains("نقد") {
            if let Some((id, _, _, _, _)) = self
                .accounts
                .iter()
                .find(|(_, norm_name, _, k, _)| k == "cash" || norm_name.contains("صندوق"))
            {
                return Some(id.clone());
            }
        }
        self.first_irt_account_id()
    }

    pub fn match_category(&self, category_hint: &str, kind: &str) -> Option<String> {
        if kind == "transfer" || self.categories.is_empty() {
            return None;
        }
        let target_kind = if kind == "income" { "income" } else { "expense" };
        let norm_hint = normalize_fa_match(category_hint);

        if let Some((id, _, _)) = self.categories.iter().find(|(_, cn, k)| {
            (k == target_kind || k.is_empty()) && (norm_hint.contains(cn.as_str()) || cn.contains(norm_hint.as_str()))
        }) {
            return Some(id.clone());
        }

        let hint_tokens: Vec<&str> = norm_hint
            .split_whitespace()
            .filter(|w| w.chars().count() >= 3)
            .collect();
        if !hint_tokens.is_empty() {
            if let Some((id, _, _)) = self.categories.iter().find(|(_, cn, k)| {
                (k == target_kind || k.is_empty()) && hint_tokens.iter().any(|t| cn.contains(t))
            }) {
                return Some(id.clone());
            }
        }

        self.categories
            .iter()
            .find(|(_, _, k)| k == target_kind || k.is_empty())
            .map(|(id, _, _)| id.clone())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IranianClassification {
    pub clean_title: String,
    pub merchant: Option<String>,
    pub category_hint: String,
    pub gl_code: String,
    pub matched_account_id: Option<String>,
    pub matched_category_id: Option<String>,
    pub confidence: f32,
}

struct MerchantRule {
    keywords: &'static [&'static str],
    merchant: &'static str,
    category: &'static str,
    gl_code: &'static str,
    title_prefix: &'static str,
}

const IRANIAN_MERCHANT_RULES: &[MerchantRule] = &[
    MerchantRule { keywords: &["اسنپ فود", "اسنپفود", "snappfood"], merchant: "اسنپ‌فود", category: "خوراک و رستوران", gl_code: "6100", title_prefix: "سفارش غذا — اسنپ‌فود" },
    MerchantRule { keywords: &["تپسی فود", "دلیون"], merchant: "تپسی‌فود", category: "خوراک و رستوران", gl_code: "6100", title_prefix: "سفارش غذا" },
    MerchantRule { keywords: &["اسنپ", "تپسی", "ماکسیم", "snapp", "tapsi", "تاکسی اینترنتی", "پیک موتوری", "الوپیک", "میاره"], merchant: "اسنپ / تپسی / پیک", category: "حمل‌ونقل", gl_code: "6100", title_prefix: "حمل‌ونقل و پیک" },
    MerchantRule { keywords: &["دیجی کالا", "دیجیکالا", "digikala", "ترب", "باسلام", "تکنولایف", "مقداد آی تی"], merchant: "دیجی‌کالا / آنلاین", category: "خرید اینترنتی و تجهیزات", gl_code: "6100", title_prefix: "خرید آنلاین — دیجی‌کالا" },
    MerchantRule { keywords: &["افق کوروش", "فروشگاه رفاه", "شهروند", "جانبو", "هایپراستار", "اکالا", "سوپرمارکت", "فروشگاه زنجیر", "اتکا", "دیجی جت"], merchant: "سوپرمارکت / فروشگاه", category: "خوراک و مایحتاج", gl_code: "6100", title_prefix: "خرید سوپرمارکتی" },
    MerchantRule { keywords: &["کافه", "رستوران", "فست فود", "پیتزا", "نانوایی", "شیرینی", "کباب", "قهوه"], merchant: "رستوران / کافه", category: "خوراک و رستوران", gl_code: "6100", title_prefix: "رستوران و کافه" },
    MerchantRule { keywords: &["بنزین", "پمپ بنزین", "جایگاه سوخت", "گازوئیل", "تعمیرگاه", "کارواش", "لوازم یدکی", "بیمه شخص ثالث", "عوارض آزادراه"], merchant: "خودرو / سوخت / عوارض", category: "خودرو و سوخت", gl_code: "6100", title_prefix: "هزینه سوخت و خودرو" },
    MerchantRule { keywords: &["همراه اول", "ایرانسل", "رایتل", "شاتل", "آسیاتک", "پارس آنلاین", "مخابرات", "بسته اینترنت", "شارژ سیمکارت"], merchant: "اپراتور / اینترنت", category: "قبوض و اینترنت", gl_code: "6100", title_prefix: "قبض اینترنت / موبایل" },
    MerchantRule { keywords: &["قبض برق", "توانیر", "قبض گاز", "آب و فاضلاب", "شهرداری", "عوارض نوسازی", "پسماند"], merchant: "خدمات شهری", category: "قبوض و خدمات", gl_code: "6100", title_prefix: "پرداخت قبض شهری" },
    MerchantRule { keywords: &["ابرآروان", "ابر آروان", "ایران سرور", "پارس پک", "لیارا", "cloudflare", "hetzner", "aws", "openai", "anthropic", "github", "gitlab", "سرور ابری", "هاست", "ثبت دامنه", "irnic"], merchant: "زیرساخت ابری / نرم‌افزار", category: "ابزار و سرویس ابری", gl_code: "6100", title_prefix: "سرویس ابری و سرور" },
    MerchantRule { keywords: &["اجاره", "رهن", "شارژ ساختمان", "مشاعات", "ودیعه مسکن"], merchant: "اجاره / ساختمان", category: "اجاره و مسکن", gl_code: "6100", title_prefix: "پرداخت اجاره / شارژ" },
    MerchantRule { keywords: &["داروخانه", "بیمارستان", "درمانگاه", "پزشک", "دندانپزشکی", "آزمایشگاه", "اسنپ دکتر", "دارو"], merchant: "درمان و داروخانه", category: "درمان و سلامت", gl_code: "6100", title_prefix: "هزینه درمان و دارو" },
    MerchantRule { keywords: &["پرداخت حقوق", "حقوق کارمند", "حقوق پرسنل", "حقوق کارکنان", "دستمزد", "عیدی", "سنوات", "پاداش پرسنل"], merchant: "حقوق و دستمزد", category: "حقوق و دستمزد", gl_code: "6300", title_prefix: "حقوق و دستمزد" },
    MerchantRule { keywords: &["تأمین اجتماعی", "تامین اجتماعی", "لیست بیمه", "حق بیمه کارکنان"], merchant: "سازمان تأمین اجتماعی", category: "بیمه تأمین اجتماعی", gl_code: "2120", title_prefix: "پرداخت حق بیمه تأمین اجتماعی" },
    MerchantRule { keywords: &["امور مالیاتی", "مالیات ارزش افزوده", "مالیات عملکرد", "سازمان مالیاتی", "دارایی", "مالیات تکلیفی", "عوارض مالیاتی"], merchant: "سازمان امور مالیاتی", category: "مالیات و عوارض", gl_code: "2150", title_prefix: "پرداخت مالیات" },
    MerchantRule { keywords: &["زرین پال", "آی دی پی", "شاپرک", "تسویه شاپرکی", "واریز پوز", "تسویه فروش", "به پرداخت", "آپ", "سپ", "سامان کیش", "سداد", "زیبال", "نکست پی"], merchant: "تسویه شاپرک / درگاه", category: "فروش و درآمد", gl_code: "4100", title_prefix: "تسویه فروش درگاه / کارتخوان" },
    MerchantRule { keywords: &["پیمانکاری", "صورت وضعیت", "حسن انجام کار", "مفاصاحساب"], merchant: "پروژه پیمانکاری", category: "پیمانکاری و پروژه", gl_code: "6100", title_prefix: "تراکنش پیمانکاری" },
    MerchantRule { keywords: &["طلا", "سکه", "تتر", "usdt", "دلار", "صرافی", "ارز", "صندوق درآمد ثابت", "بورس"], merchant: "بازار طلا / ارز / سرمایه‌گذاری", category: "سرمایه‌گذاری و دارایی", gl_code: "1510", title_prefix: "خرید / مبادله طلا یا ارز" },
    MerchantRule { keywords: &["کارمزد", "آبونمان", "صدور کارت", "سود تسهیلات", "قسط وام", "جریمه دیرکرد"], merchant: "بانک", category: "کارمزد و مالی", gl_code: "6200", title_prefix: "کارمزد / هزینه بانکی" },
    MerchantRule { keywords: &["تیپاکس", "پست پیشتاز", "چاپار", "باربری", "حمل کالا", "ماهکس"], merchant: "لجستیک و ارسال مرسوله", category: "ارسال و پست", gl_code: "6100", title_prefix: "هزینه پست و حمل کالا" },
    MerchantRule { keywords: &["یکتانت", "تپسل", "تبلیغات", "دیوار", "شیپور", "گوگل ادز", "سنجاق"], merchant: "بازاریابی و تبلیغات", category: "تبلیغات و بازاریابی", gl_code: "6100", title_prefix: "هزینه تبلیغات و بازاریابی" },
    MerchantRule { keywords: &["دیجی پی", "ازکی وام", "اسنپ پی", "تارا", "قسط اعتبار"], merchant: "اعتبار اقساطی BNPL", category: "بازپرداخت اعتبار", gl_code: "2100", title_prefix: "پرداخت قسط اعتبار BNPL" },
    MerchantRule { keywords: &["برگشت وجه", "عودت وجه", "استرداد", "لغو خرید"], merchant: "عودت و برگشت وجه", category: "عودت و برگشت وجه", gl_code: "4300", title_prefix: "برگشت وجه تراکنش" },
    MerchantRule { keywords: &["پایا", "ساتنا", "پل", "شبا", "شماره پیگیری", "حواله"], merchant: "حواله بین‌بانکی", category: "حواله و انتقال", gl_code: "1010", title_prefix: "حواله پایا / ساتنا / شبا" },
];

struct RuleMatcher {
    ac: AhoCorasick,
    pat_to_rule: Vec<usize>,
}

fn merchant_matcher() -> &'static RuleMatcher {
    static MATCHER: OnceLock<RuleMatcher> = OnceLock::new();
    MATCHER.get_or_init(|| {
        let mut pats = Vec::new();
        let mut pat_to_rule = Vec::new();
        for (rule_idx, rule) in IRANIAN_MERCHANT_RULES.iter().enumerate() {
            for &kw in rule.keywords {
                pats.push(kw);
                pat_to_rule.push(rule_idx);
            }
        }
        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(pats)
            .expect("valid merchant aho-corasick");
        RuleMatcher { ac, pat_to_rule }
    })
}

pub fn normalize_fa_match(s: &str) -> String {
    normalize_persian_digits(s)
}

pub fn match_live_account_id(bank_name: Option<&str>, raw_text: &str, kind: &str, catalog: Option<&LiveAppCatalog>) -> Option<String> {
    let cat = catalog?;
    let cc = CompiledCatalog::compile(cat);
    cc.match_account(bank_name, &normalize_fa_match(raw_text), kind)
}

pub fn match_live_category_id(category_hint: &str, kind: &str, catalog: Option<&LiveAppCatalog>) -> Option<String> {
    let cat = catalog?;
    let cc = CompiledCatalog::compile(cat);
    cc.match_category(category_hint, kind)
}

/// Zero-allocation fast path when caller already normalized `raw_text` once!
pub fn classify_with_compiled_norm(
    norm: &str,
    raw_text: &str,
    kind: &str,
    bank_name: Option<&str>,
    fallback_cat: &str,
    fallback_gl: &str,
    compiled_cat: Option<&CompiledCatalog>,
) -> IranianClassification {
    let matcher = merchant_matcher();

    // Find best matching rule in a SINGLE Aho-Corasick scan over `norm` (ignoring pure `شماره پیگیری` generic trace line if a merchant exists)
    let mut chosen_rule_idx: Option<usize> = None;
    for mat in matcher.ac.find_iter(norm) {
        let ridx = matcher.pat_to_rule[mat.pattern().as_usize()];
        let is_generic_paya = ridx == IRANIAN_MERCHANT_RULES.len() - 1;
        if !is_generic_paya {
            chosen_rule_idx = Some(ridx);
            break;
        } else if chosen_rule_idx.is_none() {
            chosen_rule_idx = Some(ridx);
        }
    }

    if let Some(ridx) = chosen_rule_idx {
        let rule = &IRANIAN_MERCHANT_RULES[ridx];
        let gl = if kind == "income" && rule.gl_code == "6100" {
            "4100"
        } else {
            rule.gl_code
        };
        let title = if let Some(b) = bank_name {
            format!("{} ({})", rule.title_prefix, b)
        } else {
            rule.title_prefix.to_string()
        };
        return IranianClassification {
            clean_title: title,
            merchant: Some(rule.merchant.to_string()),
            category_hint: rule.category.to_string(),
            gl_code: gl.to_string(),
            matched_account_id: compiled_cat.and_then(|c| c.match_account(bank_name, norm, kind)),
            matched_category_id: compiled_cat.and_then(|c| c.match_category(rule.category, kind)),
            confidence: 0.96,
        };
    }

    let cat_hint = if kind == "income" { "فروش و درآمد" } else { fallback_cat };
    let title = if let Some(b) = bank_name {
        format!(
            "{} — {}",
            if kind == "income" {
                "واریز بانکی"
            } else if kind == "transfer" {
                "انتقال حساب"
            } else {
                "پرداخت بانکی"
            },
            b
        )
    } else {
        raw_text.lines().next().unwrap_or(cat_hint).chars().take(48).collect()
    };

    IranianClassification {
        clean_title: title,
        merchant: None,
        category_hint: cat_hint.to_string(),
        gl_code: fallback_gl.to_string(),
        matched_account_id: compiled_cat.and_then(|c| c.match_account(bank_name, norm, kind)),
        matched_category_id: compiled_cat.and_then(|c| c.match_category(cat_hint, kind)),
        confidence: if bank_name.is_some() { 0.89 } else { 0.75 },
    }
}

/// Convenience wrapper normalizing `raw_text` once and classifying via `classify_with_compiled_norm`.
pub fn classify_with_compiled(
    raw_text: &str,
    kind: &str,
    bank_name: Option<&str>,
    fallback_cat: &str,
    fallback_gl: &str,
    compiled_cat: Option<&CompiledCatalog>,
) -> IranianClassification {
    let norm = normalize_persian_digits(raw_text);
    classify_with_compiled_norm(&norm, raw_text, kind, bank_name, fallback_cat, fallback_gl, compiled_cat)
}

/// High-precision deterministic classifier for Iranian transactions, SMS, CSV rows & invoices.
pub fn classify_iranian_financial_text(
    raw_text: &str,
    kind: &str,
    bank_name: Option<&str>,
    fallback_cat: &str,
    fallback_gl: &str,
    catalog: Option<&LiveAppCatalog>,
) -> IranianClassification {
    let compiled = catalog.map(CompiledCatalog::compile);
    classify_with_compiled(raw_text, kind, bank_name, fallback_cat, fallback_gl, compiled.as_ref())
}
