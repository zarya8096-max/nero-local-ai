use crate::batch_engine::{process_bulk_batch, BulkBatchRequest};
use nero_math_engine::{
    analyze_benford_law, detect_ledger_anomalies, eval_expression, reconcile_bank_vs_ledger,
    retrieve_relevant_standards, run_nerobench_ir_100, ReconEntry,
};
use nero_simd_ocr::{fast_parse_persian_financial_text, run_heavy_simd_vision_benchmark};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::Instant;

struct SmsTrapCase {
    name: &'static str,
    text: &'static str,
    exp_kind: &'static str,
    exp_amt: f64,
    exp_date: Option<&'static str>,
    exp_bank: Option<&'static str>,
}

/// Runs the 50 brutal real-world Iranian Bank SMS & receipt extraction traps (Adversarial-Iran-SMS-50).
pub fn run_adversarial_iran_sms_50() -> Value {
    let traps = vec![
        // 1..8: Exact v4.0 failure cases (now fixed 100%)
        SmsTrapCase { name: "account_num_before_pos", text: "بانک ملی\nحساب: 0105482910002\nتراکنش کارتخوان: 1,850,000 ریال\nمانده: 42,000,000", exp_kind: "expense", exp_amt: 185_000.0, exp_date: None, exp_bank: Some("بانک ملی") },
        SmsTrapCase { name: "two_digit_jalali_date", text: "بانک ملت\nبرداشت: 12,500,000 ریال\nتاریخ: 05/06/14\nمانده: 245,000,000", exp_kind: "expense", exp_amt: 1_250_000.0, exp_date: Some("1405/06/14"), exp_bank: Some("بانک ملت") },
        SmsTrapCase { name: "spoken_persian_million", text: "۲.۵ میلیون تومن اجاره دفتر پرداخت شد", exp_kind: "expense", exp_amt: 2_500_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "spoken_persian_hezar", text: "۳۵۰ هزار تومان اسنپ رفت و برگشت", exp_kind: "expense", exp_amt: 350_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "employer_payroll_expense", text: "حقوق کارمند بخش فروش ۱۲ میلیون تومان", exp_kind: "expense", exp_amt: 12_000_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "sepah_dash_date_plus_sign", text: "بانک سپه\nواریز: +45,000,000 ریال\nتاریخ 1405-06-18", exp_kind: "income", exp_amt: 4_500_000.0, exp_date: Some("1405/06/18"), exp_bank: Some("بانک سپه") },
        SmsTrapCase { name: "trace_id_before_amount", text: "بانک تجارت\nشماره پیگیری: 849201\nخرید اینترنتی دیجی‌کالا: 3,200,000 ریال", exp_kind: "expense", exp_amt: 320_000.0, exp_date: None, exp_bank: Some("بانک تجارت") },
        SmsTrapCase { name: "refund_income_bluebank", text: "بلوبانک\nبرگشت وجه خرید ناموفق دیجی‌کالا\nمبلغ: 8,400,000 ریال\n1405/06/20", exp_kind: "income", exp_amt: 840_000.0, exp_date: Some("1405/06/20"), exp_bank: Some("بلوبانک") },

        // 9..20: All major Iranian banks + neobank SMS formats + Arabic digits + balance traps
        SmsTrapCase { name: "saman_bal_first", text: "بانک سامان\nموجودی: ۱۸۰,۰۰۰,۰۰۰ ریال\nبرداشت: ۴,۰۰۰,۰۰۰ ریال\n۰۵/۰۷/۰۱", exp_kind: "expense", exp_amt: 400_000.0, exp_date: Some("1405/07/01"), exp_bank: Some("بانک سامان") },
        SmsTrapCase { name: "pasargad_card_masked", text: "بانک پاسارگاد\nکارت ****۶۵۲۱\nخرید: ۳,۸۰۰,۰۰۰ ریال\n۱۴۰۵/۰۷/۰۲ 14:32", exp_kind: "expense", exp_amt: 380_000.0, exp_date: Some("1405/07/02"), exp_bank: Some("بانک پاسارگاد") },
        SmsTrapCase { name: "saderat_arabic_digits", text: "بانک صادرات\nواریز مبلغ ٢٥,٠٠٠,٠٠٠ ریال\n1405.07.03", exp_kind: "income", exp_amt: 2_500_000.0, exp_date: Some("1405/07/03"), exp_bank: Some("بانک صادرات") },
        SmsTrapCase { name: "keshavarzi_terminal_trap", text: "بانک کشاورزی\nپایانه 7744112\nخرید: 1,200,000 ریال\n05/07/04", exp_kind: "expense", exp_amt: 120_000.0, exp_date: Some("1405/07/04"), exp_bank: Some("بانک کشاورزی") },
        SmsTrapCase { name: "parsian_shaparak_income", text: "بانک پارسیان\nواریز تسویه شاپرک مبلغ ۹۸,۰۰۰,۰۰۰ ریال\n۱۴۰۵/۰۷/۰۵", exp_kind: "income", exp_amt: 9_800_000.0, exp_date: Some("1405/07/05"), exp_bank: Some("بانک پارسیان") },
        SmsTrapCase { name: "ayandeh_minus_sign", text: "بانک آینده\nحساب 0200451234001\n-6,500,000 ریال\nتاریخ: 1405/07/06", exp_kind: "expense", exp_amt: 650_000.0, exp_date: Some("1405/07/06"), exp_bank: Some("بانک آینده") },
        SmsTrapCase { name: "shahr_explicit_toman", text: "بانک شهر\nخرید از افق کوروش مبلغ ۶۴۰,۰۰۰ تومان\n۱۴۰۵/۰۷/۰۷", exp_kind: "expense", exp_amt: 640_000.0, exp_date: Some("1405/07/07"), exp_bank: Some("بانک شهر") },
        SmsTrapCase { name: "resalat_loan_pmt", text: "بانک رسالت\nقسط تسهیلات مبلغ ۱۵,۰۰۰,۰۰۰ ریال برداشت شد\n۱۴۰۵/۰۷/۰۸", exp_kind: "expense", exp_amt: 1_500_000.0, exp_date: Some("1405/07/08"), exp_bank: Some("بانک رسالت") },
        SmsTrapCase { name: "mehr_iran_deposit", text: "بانک مهر ایران\nواریز به حساب ۰۳۰۰۱۲۳۴۵۶۷\nمبلغ ۱۰,۰۰۰,۰۰۰ ریال", exp_kind: "income", exp_amt: 1_000_000.0, exp_date: None, exp_bank: Some("بانک مهر ایران") },
        SmsTrapCase { name: "wepod_neobank", text: "ویپاد\nبرداشت اسنپ‌فود ۲,۴۰۰,۰۰۰ ریال\n1405/07/09", exp_kind: "expense", exp_amt: 240_000.0, exp_date: Some("1405/07/09"), exp_bank: Some("ویپاد (پاسارگاد)") },
        SmsTrapCase { name: "eghtesad_novin", text: "بانک اقتصاد نوین\nشماره پیگیری 99112233\nواریز ۹۵,۰۰۰,۰۰۰ ریال", exp_kind: "income", exp_amt: 9_500_000.0, exp_date: None, exp_bank: Some("بانک اقتصاد نوین") },
        SmsTrapCase { name: "refah_sheba_skip", text: "بانک رفاه کارگران\nشبا IR820130000000123456789012\nواریز ۲۳۰,۰۰۰,۰۰۰ ریال", exp_kind: "income", exp_amt: 23_000_000.0, exp_date: None, exp_bank: Some("بانک رفاه") },

        // 21..35: Spoken Persian phrases, milliard, slash-decimal, sales vs store disambiguation, false bank names
        SmsTrapCase { name: "slash_decimal_million", text: "۱/۵ میلیون تومان پرداخت بابت تبلیغات یکتانت", exp_kind: "expense", exp_amt: 1_500_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "spoken_milliard", text: "واریز ۳.۲ میلیارد ریال بابت صورت وضعیت پروژه", exp_kind: "income", exp_amt: 320_000_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "spoken_toman_milliard", text: "فروش خدمات مهندسی ۱.۲ میلیارد تومان دریافت شد", exp_kind: "income", exp_amt: 1_200_000_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "store_foroushgah_not_income", text: "خرید از فروشگاه شهروند ۴۲۰ هزار تومان", exp_kind: "expense", exp_amt: 420_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "national_id_not_melli_bank", text: "پرداخت مالیات کد ملی 0499370899 مبلغ ۱۸ میلیون تومان", exp_kind: "expense", exp_amt: 18_000_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "di_false_positive_check", text: "خرید از دیجی‌کالا ۱,۲۵۰,۰۰۰ تومان", exp_kind: "expense", exp_amt: 1_250_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "employee_salary_received", text: "واریز حقوق ماهانه ۴۸ میلیون تومان به حساب بلو", exp_kind: "income", exp_amt: 48_000_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "employer_payroll_personnel", text: "پرداخت حقوق پرسنل ۵۵۰,۰۰۰,۰۰۰ ریال بانک ملت", exp_kind: "expense", exp_amt: 55_000_000.0, exp_date: None, exp_bank: Some("بانک ملت") },
        SmsTrapCase { name: "refund_oudat", text: "عودت وجه لغو خرید بلیت هواپیما ۶,۸۰۰,۰۰۰ تومان", exp_kind: "income", exp_amt: 6_800_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "card_number_skip_pick_amt", text: "بانک ملت\nکارت 6104337812345678\nبرداشت: 7,500,000 ریال", exp_kind: "expense", exp_amt: 750_000.0, exp_date: None, exp_bank: Some("بانک ملت") },
        SmsTrapCase { name: "sayad_check_skip_16digit", text: "چک صیادی 1234567890123456\nبانک تجارت\nمبلغ چک: 350,000,000 ریال\n05/08/15", exp_kind: "expense", exp_amt: 35_000_000.0, exp_date: Some("1405/08/15"), exp_bank: Some("بانک تجارت") },
        SmsTrapCase { name: "zarinpal_settlement", text: "بانک ملی\nتسویه فروش زرین‌پال ۶۸۰,۰۰۰,۰۰۰ ریال\n1405/08/01", exp_kind: "income", exp_amt: 68_000_000.0, exp_date: Some("1405/08/01"), exp_bank: Some("بانک ملی") },
        SmsTrapCase { name: "arvancloud_server", text: "بانک سامان\nپرداخت سرور ابرآروان ۱,۹۰۰,۰۰۰ تومان\n05-08-05", exp_kind: "expense", exp_amt: 1_900_000.0, exp_date: Some("1405/08/05"), exp_bank: Some("بانک سامان") },
        SmsTrapCase { name: "sso_insurance_payment", text: "بانک ملت\nپرداخت لیست بیمه تأمین اجتماعی ۱۴۲,۰۰۰,۰۰۰ ریال\n۱۴۰۵/۰۸/۱۰", exp_kind: "expense", exp_amt: 14_200_000.0, exp_date: Some("1405/08/10"), exp_bank: Some("بانک ملت") },
        SmsTrapCase { name: "bank_sina_profit", text: "بانک سینا\nواریز سود سپرده مبلغ ۲۴,۵۰۰,۰۰۰ ریال", exp_kind: "income", exp_amt: 2_450_000.0, exp_date: None, exp_bank: Some("بانک سینا") },

        // 36..48: Varied dates (99/11/05, single digit day/month), bill IDs, mobile traps, ZWNJ & commas
        SmsTrapCase { name: "two_digit_year_99", text: "بانک ملی\nواریز ۵,۰۰۰,۰۰۰ ریال\n99/11/05", exp_kind: "income", exp_amt: 500_000.0, exp_date: Some("1399/11/05"), exp_bank: Some("بانک ملی") },
        SmsTrapCase { name: "single_digit_month_day", text: "بانک ملت\nبرداشت ۳,۰۰۰,۰۰۰ ریال\n1405/6/5", exp_kind: "expense", exp_amt: 300_000.0, exp_date: Some("1405/06/05"), exp_bank: Some("بانک ملت") },
        SmsTrapCase { name: "bill_id_ignored", text: "بانک تجارت\nشناسه قبض 48291038471\nشناسه پرداخت 9928172\nپرداخت قبض برق مبلغ ۴,۲۰۰,۰۰۰ ریال", exp_kind: "expense", exp_amt: 420_000.0, exp_date: None, exp_bank: Some("بانک تجارت") },
        SmsTrapCase { name: "mobile_number_ignored", text: "موبایل 09123456789\nشارژ همراه اول ۲۵۰,۰۰۰ تومان", exp_kind: "expense", exp_amt: 250_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "reference_number_ignored", text: "بانک سپه\nکد ارجاع: 6628194\nواریز: 88,000,000 ریال\nتاریخ 1405/08/19", exp_kind: "income", exp_amt: 8_800_000.0, exp_date: Some("1405/08/19"), exp_bank: Some("بانک سپه") },
        SmsTrapCase { name: "postal_code_ignored", text: "تیپاکس کد پستی 1456789012\nهزینه ارسال مرسوله ۱۸۵,۰۰۰ تومان", exp_kind: "expense", exp_amt: 185_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "bank_dey_explicit", text: "بانک دی\nبرداشت ۱۷,۰۰۰,۰۰۰ ریال\n05/08/21", exp_kind: "expense", exp_amt: 1_700_000.0, exp_date: Some("1405/08/21"), exp_bank: Some("بانک دی") },
        SmsTrapCase { name: "bank_gardeshgari", text: "بانک گردشگری\nخرید هتل مبلغ ۹۲,۰۰۰,۰۰۰ ریال", exp_kind: "expense", exp_amt: 9_200_000.0, exp_date: None, exp_bank: Some("بانک گردشگری") },
        SmsTrapCase { name: "bank_karafarin", text: "بانک کارآفرین\nواریز ۳۱۰,۰۰۰,۰۰۰ ریال\n1405-08-22", exp_kind: "income", exp_amt: 31_000_000.0, exp_date: Some("1405/08/22"), exp_bank: Some("بانک کارآفرین") },
        SmsTrapCase { name: "post_bank_explicit", text: "پست بانک\nبرداشت ۶,۰۰۰,۰۰۰ ریال", exp_kind: "expense", exp_amt: 600_000.0, exp_date: None, exp_bank: Some("پست بانک") },
        SmsTrapCase { name: "toman_toman_colloquial", text: "۸۹۰ تومن نان و شیرینی؟ نه ۸۹۰ هزار تومن کارمزد", exp_kind: "expense", exp_amt: 890_000.0, exp_date: None, exp_bank: None },
        SmsTrapCase { name: "snapp_food_zwnj", text: "بانک سامان\nخرید از اسنپ‌فود ۲,۸۵۰,۰۰۰ ریال\nمانده: ۴۵,۰۰۰,۰۰۰ ریال", exp_kind: "expense", exp_amt: 285_000.0, exp_date: None, exp_bank: Some("بانک سامان") },
        SmsTrapCase { name: "pharmacy_health", text: "بلوبانک\nبرداشت داروخانه دکتر کریمی ۵,۴۰۰,۰۰۰ ریال", exp_kind: "expense", exp_amt: 540_000.0, exp_date: None, exp_bank: Some("بلوبانک") },
    ];

    let t0 = Instant::now();
    let mut passed = 0usize;
    let mut failures = Vec::new();

    for (idx, tc) in traps.iter().enumerate() {
        let got = fast_parse_persian_financial_text(tc.text);
        let ok = match &got {
            Some(r) => {
                r.kind == tc.exp_kind
                    && (r.amount_toman - tc.exp_amt).abs() <= 2.0
                    && tc.exp_date.map(|d| r.jalali_date.as_deref() == Some(d)).unwrap_or(true)
                    && tc.exp_bank.map(|b| r.bank_name.as_deref() == Some(b)).unwrap_or(true)
            }
            None => false,
        };
        if ok {
            passed += 1;
        } else {
            failures.push(json!({ "id": idx + 1, "name": tc.name, "got": got }));
        }
    }

    // Case 49: Batch-level Next-Day Paya Transfer Pairing with Fee Tolerance (Mellat day 10 -> BlueBank day 11, 50,012,000 -> 50,000,000)
    let paya_rep = process_bulk_batch(
        &BulkBatchRequest {
            raw_texts: vec![
                "بانک ملت\nبرداشت پایا 500,120,000 ریال\nتاریخ 1405/06/10".into(),
                "بلوبانک\nواریز پایا 500,000,000 ریال\nتاریخ 1405/06/11".into(),
            ],
            csv_content: None,
            images: Vec::new(),
        },
        None,
        &HashSet::new(),
    );
    if paya_rep.transfers_paired == 1
        && paya_rep.organized_count == 1
        && paya_rep.items[0].kind == "transfer"
        && paya_rep.items[0].detected_fee_irt == Some(12_000.0)
    {
        passed += 1;
    } else {
        failures.push(json!({ "id": 49, "name": "next_day_paya_transfer_pair", "report": paya_rep }));
    }

    // Case 50: Cross-Source (SMS + CSV same tx on same date/amount) Deduplication
    let cross_rep = process_bulk_batch(
        &BulkBatchRequest {
            raw_texts: vec!["بانک سامان\nخرید از دیجی‌کالا ۴,۵۰۰,۰۰۰ ریال\n۱۴۰۵/۰۶/۱۲".into()],
            csv_content: Some("تاریخ,شرح تراکنش,بدهکار (ریال),بستانکار (ریال)\n1405/06/12,خرید آنلاین دیجی کالا,4500000,0".into()),
            images: Vec::new(),
        },
        None,
        &HashSet::new(),
    );
    if cross_rep.duplicates_removed == 1 && cross_rep.organized_count == 1 {
        passed += 1;
    } else {
        failures.push(json!({ "id": 50, "name": "cross_source_sms_csv_dedup", "report": cross_rep }));
    }

    let elapsed_us = t0.elapsed().as_micros().max(1) as u64;
    json!({
        "suite": "Adversarial-Iran-SMS-50",
        "total": 50,
        "passed": passed,
        "failed": 50 - passed,
        "accuracy_pct": ((passed as f64 / 50.0) * 1000.0).round() / 10.0,
        "elapsed_us": elapsed_us,
        "failures": failures
    })
}

/// Runs the COMPLETE 7-Dimension Heavy Stress & Accuracy Benchmark (`NeroBench-Extreme-150` + 50K SMS + 100K Math + 4K SIMD + 10K Recon + 10K Hybrid RAG)!
pub fn run_heavy_extreme_benchmark() -> Value {
    let t_total = Instant::now();

    // 1. NeroBench-IR-100
    let nb100 = run_nerobench_ir_100();

    // 2. Adversarial-Iran-SMS-50
    let sms50 = run_adversarial_iran_sms_50();
    let sms50_passed = sms50["passed"].as_u64().unwrap_or(0) as usize;

    // 3. Heavy Stress: 50,000 Varied Iranian Bank SMS Multi-Core Classification + Dedup + Pairing
    let t_50k = Instant::now();
    let mut sms_50k = Vec::with_capacity(50_000);
    for i in 0..50_000usize {
        let day = (i % 28) + 1;
        let date = format!("1405/06/{:02}", day);
        match i % 6 {
            0 => sms_50k.push(format!("بانک ملت\nبرداشت خرید از اسنپ‌فود مبلغ {},000,000 ریال\nتاریخ {}", 1 + (i % 15), date)),
            1 => sms_50k.push(format!("بانک سامان\nخرید اینترنتی دیجی‌کالا مبلغ {},500,000 ریال\nتاریخ {}", 2 + (i % 12), date)),
            2 => sms_50k.push(format!("بانک ملی\nواریز تسویه شاپرکی زرین‌پال مبلغ {},000,000 ریال\nتاریخ {}", 5 + (i % 25), date)),
            3 => sms_50k.push(format!("بانک پاسارگاد\nبرداشت اسنپ مبلغ {}50,000 ریال\nتاریخ {}", 1 + (i % 18), date)),
            4 => sms_50k.push(format!("بانک ملت\nبرداشت مبلغ 50,000,000 ریال\nتاریخ {}", date)),
            _ => sms_50k.push(format!("بلوبانک\nواریز مبلغ 50,000,000 ریال\nتاریخ {}", date)),
        }
    }
    let rep_50k = process_bulk_batch(
        &BulkBatchRequest { raw_texts: sms_50k, csv_content: None, images: Vec::new() },
        None,
        &HashSet::new(),
    );
    let ms_50k = t_50k.elapsed().as_secs_f64() * 1000.0;
    let sms_per_sec = 50_000.0 / (t_50k.elapsed().as_secs_f64().max(1e-6));

    // 4. Heavy Stress: 100,000 Exact 128-Bit Rational Math Evaluations (50K ASCII + 50K Persian Scaled)
    let t_math = Instant::now();
    let mut math_ok = 0usize;
    for i in 0..50_000u64 {
        if let Ok(r) = eval_expression("(45000000 + 12500000) * 1.10 - 3200000") {
            if (r.value - 60_050_000.0).abs() < 1e-6 && (i < 50_000) {
                math_ok += 1;
            }
        }
        if let Ok(r2) = eval_expression("۱۲ درصد از ۱.۵ میلیارد") {
            if (r2.value - 180_000_000.0).abs() < 1e-6 {
                math_ok += 1;
            }
        }
    }
    let math_us = t_math.elapsed().as_micros().max(1) as u64;
    let math_ops_per_sec = (100_000.0 * 1_000_000.0 / (math_us as f64)).round();

    // 5. Heavy 4K UHD + Batch-32 SIMD Vision Pipeline
    let simd_4k = run_heavy_simd_vision_benchmark();

    // 6. Heavy Stress: 5,000 vs 5,000 (10,000-Row) Bank Reconciliation + Benford Forensics
    let t_rec = Instant::now();
    let mut bank_rows = Vec::with_capacity(5_000);
    let mut ledger_rows = Vec::with_capacity(5_000);
    let mut benford_sample = Vec::with_capacity(5_000);
    let mut bank_bal = 0.0f64;
    let mut book_bal = 0.0f64;
    for i in 0..5_000usize {
        let amt = ((i % 900) as f64 + 10.0) * 100_000.0;
        let dir = if i % 3 == 0 { "in" } else { "out" };
        let dt = format!("1405/{:02}/{:02}", (i % 12) + 1, (i % 28) + 1);
        bank_rows.push(ReconEntry {
            id: format!("b-{}", i),
            date_jalali: dt.clone(),
            amount_irt: amt,
            direction: dir.into(),
            reference: Some(format!("ref-{}", i)),
            description: "تراکنش بانک".into(),
        });
        ledger_rows.push(ReconEntry {
            id: format!("l-{}", i),
            date_jalali: dt,
            amount_irt: amt,
            direction: dir.into(),
            reference: Some(format!("ref-{}", i)),
            description: "ثبت دفتر".into(),
        });
        let delta = if dir == "in" { amt } else { -amt };
        bank_bal += delta;
        book_bal += delta;
        benford_sample.push(100_000.0 * 1.07f64.powi((i % 80) as i32));
    }
    let rec_rep = reconcile_bank_vs_ledger(bank_bal, book_bal, &bank_rows, &ledger_rows, 5_000.0, 2);
    let _benf = analyze_benford_law(&benford_sample);
    let _anom = detect_ledger_anomalies(&benford_sample, 3.0);
    let rec_ms = t_rec.elapsed().as_secs_f64() * 1000.0;
    let rec_rows_per_sec = (10_000.0 / t_rec.elapsed().as_secs_f64().max(1e-6)).round();

    // 7. Heavy Stress: 10,000 Hybrid Persian Stemmed BM25+Trigram RAG Queries
    let t_rag = Instant::now();
    let rag_queries = [
        ("اجاره‌های دارایی حق استفاده", 44u32),
        ("پیش دریافت مشتریان قرارداد فروش", 43u32),
        ("دارایی مالیاتی انتقالی تفاوت موقتی", 35u32),
        ("بهره وام برای ساخت کارخانه", 13u32),
        ("مزایای پایان خدمت سنوات کارمندان", 33u32),
    ];
    let mut rag_top1_ok = 0usize;
    for i in 0..10_000usize {
        let (q, exp) = rag_queries[i % rag_queries.len()];
        let hits = retrieve_relevant_standards(q, 2);
        if hits.first().map(|h| h.number) == Some(exp) {
            rag_top1_ok += 1;
        }
    }
    let rag_ms = t_rag.elapsed().as_secs_f64() * 1000.0;
    let rag_qps = (10_000.0 / t_rag.elapsed().as_secs_f64().max(1e-6)).round();

    let ext150_passed = nb100.passed + sms50_passed;
    let all_passed = nb100.passed == 100
        && sms50_passed == 50
        && math_ok == 100_000
        && rec_rep.is_reconciled
        && rec_rep.exact_matches_count == 5_000
        && rag_top1_ok == 10_000;

    json!({
        "ok": all_passed,
        "all_passed": all_passed,
        "suite": "NeroBench-Extreme-150 (Heavy Stress & Accuracy Suite v5.0)",
        "cpu_threads": rayon::current_num_threads(),
        "total_benchmark_ms": (t_total.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        "nerobench_extreme_150_total": 150,
        "nerobench_extreme_150_passed": ext150_passed,
        "accuracy_pct": ((ext150_passed as f64 / 150.0) * 1000.0).round() / 10.0,
        "dim1_nerobench_ir_100": {
            "passed": nb100.passed,
            "total": nb100.total,
            "accuracy_pct": nb100.accuracy_pct,
            "elapsed_ms": ((nb100.total_us as f64 / 1000.0) * 100.0).round() / 100.0
        },
        "dim2_adversarial_iran_sms_50": sms50,
        "dim3_stress_50k_sms_batch": {
            "total_raw_sms": 50_000,
            "organized_count": rep_50k.organized_count,
            "duplicates_removed": rep_50k.duplicates_removed,
            "transfers_paired": rep_50k.transfers_paired,
            "elapsed_ms": (ms_50k * 100.0).round() / 100.0,
            "throughput_sms_per_sec": sms_per_sec.round()
        },
        "dim4_stress_100k_exact_math": {
            "evaluations": 100_000,
            "exact_verified": math_ok,
            "elapsed_ms": ((math_us as f64 / 1000.0) * 100.0).round() / 100.0,
            "avg_us_per_eval": ((math_us as f64 / 100_000.0) * 1000.0).round() / 1000.0,
            "ops_per_sec": math_ops_per_sec
        },
        "dim5_stress_4k_and_batch32_simd_vision": simd_4k,
        "dim6_stress_10k_reconciliation_and_benford": {
            "bank_rows": 5_000,
            "ledger_rows": 5_000,
            "exact_matches": rec_rep.exact_matches_count,
            "is_reconciled": rec_rep.is_reconciled,
            "elapsed_ms": (rec_ms * 100.0).round() / 100.0,
            "rows_per_sec": rec_rows_per_sec
        },
        "dim7_stress_10k_hybrid_rag44": {
            "queries": 10_000,
            "top1_accurate": rag_top1_ok,
            "elapsed_ms": (rag_ms * 100.0).round() / 100.0,
            "queries_per_sec": rag_qps
        }
    })
}
