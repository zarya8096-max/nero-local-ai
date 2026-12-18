use crate::solvers::{all_44_iranian_standards, IranianStandardEntry};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandardSearchHit {
    pub number: u32,
    pub title_fa: String,
    pub status: String,
    pub ifrs_equiv: String,
    pub key_gl_and_rule_fa: String,
    pub bm25_score: f64,
}

fn extra_keywords_for_standard(num: u32) -> &'static str {
    match num {
        1 => "ترازنامه صورت وضعیت مالی سود و زیان جامع جاری غیرجاری یادداشت توضیحی",
        2 => "وجه نقد جریان نقدی عملیاتی سرمایه‌گذاری تامین مالی",
        3 => "درآمد فروش کالا خدمات لغو جایگزین استاندارد ۴۳",
        4 => "ذخیره بدهی احتمالی دارایی احتمالی دعوای حقوقی ضمانت",
        5 => "رویداد بعد از ترازنامه تعدیلی غیرتعدیلی",
        8 => "موجودی کالا انبار قیمت تمام شده فایفو میانگین موزون لایفو کاهش ارزش NRV LCNRV ضایعات",
        10 => "یارانه کمک بلاعوض دولت",
        11 => "دارایی ثابت مشهود اموال ماشین آلات ساختمان استهلاک خط مستقیم نزولی تجدید ارزیابی",
        12 => "اشخاص وابسته سهامداران مدیران معاملات شرکت گروه",
        13 => "مخارج تامین مالی بهره وام ساخت کارخانه ساختمان پروژه سرمایه‌ای شدن دارایی واجد شرایط",
        15 => "سرمایه گذاری سهام اوراق مشارکت سریع المعامله بلندمدت",
        16 => "نرخ ارز دلار یورو درهم تسعیر اقلام پولی سود زیان تسعیر ارز",
        17 => "دارایی نامشهود نرم افزار سرقفلی برند تحقیق توسعه اختراع",
        18 => "صورت مالی جداگانه فرعی",
        20 => "شرکت وابسته روش ارزش ویژه نفوذ قابل ملاحظه",
        22 => "گزارش میاندوره‌ای فصلی سه ماهه شش ماهه",
        24 => "قبل از بهره برداری شرکت تاسیس",
        25 => "قسمت های مختلف گزارشگری بخش",
        26 => "کشاورزی دامداری محصولات زیستی باغ",
        30 => "سود هر سهم EPS تقلیل یافته",
        31 => "نگهداری شده برای فروش عملیات متوقف شده",
        32 => "کاهش ارزش دارایی مبلغ بازیافتنی",
        33 => "سنوات مزایای پایان خدمت کارمند بازنشستگی قانون کار ماده ۲۴",
        34 => "تغییر رویه اشتباه حسابداری تعدیل سنواتی برآورد",
        35 => "مالیات بر درآمد ماده ۱۰۵ انتقالی دارایی مالیاتی انتقالی بدهی تفاوت موقتی دائمی DTA DTL",
        38 => "ترکیب تجاری ادغام تحصیل سرقفلی",
        39 => "صورت مالی تلفیقی کنترل هلدینگ شرکت مادر",
        40 => "مشارکت خاص عملیات مشترک",
        42 => "ارزش منصفانه سطح ۱ ۲ ۳",
        43 => "قرارداد با مشتریان پیش دریافت تعهد عملکردی ۵ مرحله پیمانکاری ساخت املاک درآمد IFRS 15",
        44 => "اجاره لیزینگ حق استفاده بدهی اجاره ارزش فعلی PV قسط IFRS 16 جایگزین ۲۱",
        _ => "",
    }
}

fn tokenize_persian(text: &str) -> Vec<String> {
    let cleaned: String = text
        .chars()
        .map(|c| match c {
            'ي' => 'ی',
            'ك' => 'ک',
            '۰' | '٠' => '0',
            '۱' | '١' => '1',
            '۲' | '٢' => '2',
            '۳' | '٣' => '3',
            '۴' | '٤' => '4',
            '۵' | '٥' => '5',
            '۶' | '٦' => '6',
            '۷' | '٧' => '7',
            '۸' | '٨' => '8',
            '۹' | '٩' => '9',
            '\u{200c}' => ' ',
            ch if ch.is_alphanumeric() => ch,
            _ => ' ',
        })
        .collect();

    cleaned
        .to_lowercase()
        .split_whitespace()
        .filter(|t| t.chars().count() >= 2 && !matches!(*t, "در" | "به" | "از" | "با" | "که" | "این" | "است" | "چیست" | "کدام" | "چیه"))
        .map(String::from)
        .collect()
}

/// Real BM25 Inverted-Index Semantic Retriever over ALL 44 Official Iranian National Accounting Standards (`audit.org.ir`).
pub fn retrieve_relevant_standards(query: &str, top_k: usize) -> Vec<StandardSearchHit> {
    let all: Vec<IranianStandardEntry> = all_44_iranian_standards();
    let q_tokens = tokenize_persian(query);
    if q_tokens.is_empty() {
        return Vec::new();
    }

    let docs: Vec<Vec<String>> = all
        .iter()
        .map(|s| {
            let full = format!(
                "{} {} {} {} {}",
                s.number,
                s.title_fa,
                s.ifrs_equiv,
                s.key_gl_and_rule_fa,
                extra_keywords_for_standard(s.number)
            );
            tokenize_persian(&full)
        })
        .collect();

    let n_docs = docs.len() as f64;
    let avg_dl = docs.iter().map(|d| d.len() as f64).sum::<f64>() / n_docs.max(1.0);

    // Document frequency per query term
    let mut df: HashMap<String, usize> = HashMap::new();
    let q_set: HashSet<&String> = q_tokens.iter().collect();
    for doc in &docs {
        let doc_set: HashSet<&String> = doc.iter().collect();
        for qt in &q_set {
            if doc_set.contains(qt) {
                *df.entry((*qt).clone()).or_insert(0) += 1;
            }
        }
    }

    let k1 = 1.5f64;
    let b = 0.75f64;
    let mut scored: Vec<(f64, &IranianStandardEntry)> = all
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let doc = &docs[idx];
            let dl = doc.len() as f64;
            let mut score = 0.0f64;
            for qt in &q_tokens {
                let tf = doc.iter().filter(|t| *t == qt).count() as f64;
                if tf > 0.0 {
                    let df_q = *df.get(qt).unwrap_or(&0) as f64;
                    let idf = ((n_docs - df_q + 0.5) / (df_q + 0.5) + 1.0).ln();
                    let denom = tf + k1 * (1.0 - b + b * (dl / avg_dl.max(1.0)));
                    score += idf * ((tf * (k1 + 1.0)) / denom);
                }
            }
            // Prefer active standards slightly when superseded and replacement match equally
            if score > 0.0 && s.status == "active" {
                score *= 1.15;
            }
            (score, s)
        })
        .filter(|(sc, _)| *sc > 0.0)
        .collect();

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(top_k.max(1))
        .map(|(sc, s)| StandardSearchHit {
            number: s.number,
            title_fa: s.title_fa.to_string(),
            status: s.status.to_string(),
            ifrs_equiv: s.ifrs_equiv.to_string(),
            key_gl_and_rule_fa: s.key_gl_and_rule_fa.to_string(),
            bm25_score: (sc * 100.0).round() / 100.0,
        })
        .collect()
}
