use serde::{Deserialize, Serialize};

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
    MerchantRule { keywords: &["اسنپ‌فود", "اسنپ فود", "snappfood"], merchant: "اسنپ‌فود", category: "خوراک و رستوران", gl_code: "6100", title_prefix: "سفارش غذا — اسنپ‌فود" },
    MerchantRule { keywords: &["اسنپ", "تپسی", "ماکسیم", "snapp", "tapsi"], merchant: "اسنپ / تپسی", category: "حمل‌ونقل", gl_code: "6100", title_prefix: "حمل‌ونقل شهری" },
    MerchantRule { keywords: &["دیجی‌کالا", "دیجی کالا", "digikala", "ترب", "باسلام"], merchant: "دیجی‌کالا / آنلاین", category: "خرید اینترنتی و تجهیزات", gl_code: "6100", title_prefix: "خرید آنلاین — دیجی‌کالا" },
    MerchantRule { keywords: &["افق کوروش", "رفاه", "شهروند", "جانبو", "هایپراستار", "اکالا", "سوپرمارکت", "فروشگاه زنجیر"], merchant: "سوپرمارکت / فروشگاه", category: "خوراک و مایحتاج", gl_code: "6100", title_prefix: "خرید سوپرمارکتی" },
    MerchantRule { keywords: &["کافه", "رستوران", "فست‌فود", "پیتزا", "نانوایی", "شیرینی"], merchant: "رستوران / کافه", category: "خوراک و رستوران", gl_code: "6100", title_prefix: "رستوران و کافه" },
    MerchantRule { keywords: &["بنزین", "پمپ بنزین", "جایگاه سوخت", "گازوئیل", "تعمیرگاه", "کارواش"], merchant: "جایگاه سوخت / خودرو", category: "خودرو و سوخت", gl_code: "6100", title_prefix: "هزینه سوخت و خودرو" },
    MerchantRule { keywords: &["همراه اول", "ایرانسل", "رایتل", "شاتل", "آسیاتک", "پارس‌آنلاین", "تلفن", "اینترنت", "شارژ"], merchant: "اپراتور / اینترنت", category: "قبوض و اینترنت", gl_code: "6100", title_prefix: "قبض اینترنت / موبایل" },
    MerchantRule { keywords: &["قبض برق", "توانیر", "قبض گاز", "آب و فاضلاب", "شهرداری", "عوارض"], merchant: "خدمات شهری", category: "قبوض و خدمات", gl_code: "6100", title_prefix: "پرداخت قبض شهری" },
    MerchantRule { keywords: &["ابرآروان", "آروان", "ایران‌سرور", "پارس‌پک", "لیارا", "cloudflare", "hetzner", "aws", "openai", "سرور", "هاست", "دامنه"], merchant: "زیرساخت ابری / نرم‌افزار", category: "ابزار و سرویس ابری", gl_code: "6100", title_prefix: "سرویس ابری و سرور" },
    MerchantRule { keywords: &["اجاره", "رهن", "شارژ ساختمان", "مشاعات"], merchant: "اجاره / ساختمان", category: "اجاره و مسکن", gl_code: "6100", title_prefix: "پرداخت اجاره / شارژ" },
    MerchantRule { keywords: &["داروخانه", "بیمارستان", "درمانگاه", "پزشک", "دندانپزشکی", "آزمایشگاه"], merchant: "درمان و داروخانه", category: "درمان و سلامت", gl_code: "6100", title_prefix: "هزینه درمان و دارو" },
    MerchantRule { keywords: &["حقوق", "دستمزد", "عیدی", "سنوات", "پاداش"], merchant: "حقوق و دستمزد", category: "حقوق و دستمزد", gl_code: "6300", title_prefix: "حقوق و دستمزد" },
    MerchantRule { keywords: &["تأمین اجتماعی", "تامین اجتماعی", "لیست بیمه"], merchant: "سازمان تأمین اجتماعی", category: "بیمه تأمین اجتماعی", gl_code: "2120", title_prefix: "پرداخت حق بیمه تأمین اجتماعی" },
    MerchantRule { keywords: &["امور مالیاتی", "مالیات", "دارایی", "ارزش افزوده", "کد اقتصادی"], merchant: "سازمان امور مالیاتی", category: "مالیات و عوارض", gl_code: "2150", title_prefix: "پرداخت مالیات" },
    MerchantRule { keywords: &["زرین‌پال", "زرین پال", "آی‌دی‌پی", "شاپرک", "تسویه شاپرکی", "واریز پوز", "دستگاه پوز"], merchant: "تسویه شاپرک / درگاه", category: "فروش و درآمد", gl_code: "4100", title_prefix: "تسویه فروش درگاه / کارتخوان" },
    MerchantRule { keywords: &["پیمانکاری", "صورت وضعیت", "صورت‌وضعیت", "حسن انجام کار"], merchant: "پروژه پیمانکاری", category: "پیمانکاری و پروژه", gl_code: "6100", title_prefix: "تراکنش پیمانکاری" },
    MerchantRule { keywords: &["طلا", "سکه", "تتر", "usdt", "دلار", "صرافی", "ارز"], merchant: "بازار طلا / ارز", category: "سرمایه‌گذاری و دارایی", gl_code: "1510", title_prefix: "خرید / مبادله طلا یا ارز" },
    MerchantRule { keywords: &["کارمزد", "آبونمان", "صدور کارت", "سود بانکی", "جریمه"], merchant: "بانک", category: "کارمزد و مالی", gl_code: "6200", title_prefix: "کارمزد / هزینه بانکی" },
    MerchantRule { keywords: &["پایا", "ساتنا", "پل", "شبا", "شماره پیگیری", "حواله"], merchant: "حواله بین‌بانکی", category: "حواله و انتقال", gl_code: "1010", title_prefix: "حواله پایا / ساتنا / شبا" },
];

pub fn normalize_fa_match(s: &str) -> String {
    s.replace('ي', "ی")
        .replace('ك', "ک")
        .replace('\u{200c}', " ")
        .to_lowercase()
}

pub fn match_live_account_id(bank_name: Option<&str>, raw_text: &str, kind: &str, catalog: Option<&LiveAppCatalog>) -> Option<String> {
    let cat = catalog?;
    if cat.accounts.is_empty() {
        return None;
    }
    let norm_raw = normalize_fa_match(raw_text);
    if let Some(bn) = bank_name {
        let short = normalize_fa_match(bn).replace("بانک ", "").trim().to_string();
        if let Some(acc) = cat.accounts.iter().find(|a| normalize_fa_match(&a.name).contains(&short)) {
            return Some(acc.id.clone());
        }
    }
    // Check if account name appears directly inside raw SMS/line
    if let Some(acc) = cat.accounts.iter().find(|a| {
        let an = normalize_fa_match(&a.name);
        !an.is_empty() && norm_raw.contains(&an)
    }) {
        return Some(acc.id.clone());
    }
    // Check card-to-card cash fallback
    let prefer_cash = kind != "transfer" && norm_raw.contains("نقد");
    if prefer_cash {
        if let Some(acc) = cat.accounts.iter().find(|a| a.kind == "cash" || normalize_fa_match(&a.name).contains("صندوق")) {
            return Some(acc.id.clone());
        }
    }
    cat.accounts
        .iter()
        .find(|a| a.currency == "IRT" || a.currency.is_empty())
        .or_else(|| cat.accounts.first())
        .map(|a| a.id.clone())
}

pub fn match_live_category_id(category_hint: &str, kind: &str, catalog: Option<&LiveAppCatalog>) -> Option<String> {
    let cat = catalog?;
    if kind == "transfer" || cat.categories.is_empty() {
        return None;
    }
    let target_kind = if kind == "income" { "income" } else { "expense" };
    let norm_hint = normalize_fa_match(category_hint);

    // 1. Exact/substring match on category name within matching kind
    if let Some(found) = cat.categories.iter().find(|c| {
        (c.kind == target_kind || c.kind.is_empty()) && {
            let cn = normalize_fa_match(&c.name);
            norm_hint.contains(&cn) || cn.contains(&norm_hint)
        }
    }) {
        return Some(found.id.clone());
    }

    // 2. Token overlap match
    let hint_tokens: Vec<&str> = norm_hint.split_whitespace().filter(|w| w.chars().count() >= 3).collect();
    if !hint_tokens.is_empty() {
        if let Some(found) = cat.categories.iter().find(|c| {
            (c.kind == target_kind || c.kind.is_empty()) && {
                let cn = normalize_fa_match(&c.name);
                hint_tokens.iter().any(|t| cn.contains(t))
            }
        }) {
            return Some(found.id.clone());
        }
    }

    // 3. Fallback to first matching-kind category
    cat.categories
        .iter()
        .find(|c| c.kind == target_kind || c.kind.is_empty())
        .map(|c| c.id.clone())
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
    let norm = normalize_fa_match(raw_text);
    for rule in IRANIAN_MERCHANT_RULES {
        if rule.keywords.iter().any(|kw| norm.contains(kw)) {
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
                matched_account_id: match_live_account_id(bank_name, raw_text, kind, catalog),
                matched_category_id: match_live_category_id(rule.category, kind, catalog),
                confidence: 0.94,
            };
        }
    }

    let cat_hint = if kind == "income" { "فروش و درآمد" } else { fallback_cat };
    let title = if let Some(b) = bank_name {
        format!("{} — {}", if kind == "income" { "واریز بانکی" } else if kind == "transfer" { "انتقال حساب" } else { "پرداخت بانکی" }, b)
    } else {
        raw_text.lines().next().unwrap_or(cat_hint).chars().take(48).collect()
    };

    IranianClassification {
        clean_title: title,
        merchant: None,
        category_hint: cat_hint.to_string(),
        gl_code: fallback_gl.to_string(),
        matched_account_id: match_live_account_id(bank_name, raw_text, kind, catalog),
        matched_category_id: match_live_category_id(cat_hint, kind, catalog),
        confidence: if bank_name.is_some() { 0.88 } else { 0.72 },
    }
}
