pub mod batch_engine;
pub mod classifier;
pub mod executor;
pub mod heavy_bench;

pub use batch_engine::{
    build_tx_fingerprint, parse_iranian_bank_csv, process_bulk_batch,
    run_worker_throughput_benchmark, split_bulk_persian_sms_blob, BatchWorkReport,
    BulkBatchRequest, NamedImageInput, OrganizedWorkItem,
};
pub use classifier::{
    classify_iranian_financial_text, classify_with_compiled, CompiledCatalog,
    IranianClassification, LiveAccount, LiveAppCatalog, LiveCategory,
};
pub use executor::{
    collect_dropzone_files, default_port_for_app, dropzone_root_dir, execute_work_directive,
    resolve_target_app, JobStore, WorkDirectiveRequest, WorkStepLog, WorkerJobRecord,
};
pub use heavy_bench::{run_adversarial_iran_sms_50, run_heavy_extreme_benchmark};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_parallel_1000_sms_dedup_transfer_pairing_and_throughput() {
        let bench = run_worker_throughput_benchmark(1000);
        assert_eq!(bench["ok"], true);
        assert_eq!(bench["total_raw_sms"], 1000);
        assert_eq!(bench["duplicates_removed"].as_u64().unwrap(), 790, "{}", bench);
        // 14 same-day 5M transfers + 14 next-day Paya/Satna 5M pairings when generator cycles across days!
        assert!(bench["transfers_paired"].as_u64().unwrap() >= 14, "{}", bench);
        assert!(bench["throughput_sms_per_sec"].as_f64().unwrap() > 1000.0, "{}", bench);
    }

    #[test]
    fn test_iranian_bank_csv_parser_and_live_catalog_mapping() {
        let cat = LiveAppCatalog {
            accounts: vec![
                LiveAccount { id: "acc_mellat".into(), name: "بانک ملت".into(), kind: "bank".into(), currency: "IRT".into() },
                LiveAccount { id: "acc_saman".into(), name: "بانک سامان".into(), kind: "bank".into(), currency: "IRT".into() },
            ],
            categories: vec![
                LiveCategory { id: "cat_food".into(), name: "خوراک و رستوران".into(), kind: "expense".into() },
                LiveCategory { id: "cat_sales".into(), name: "فروش".into(), kind: "income".into() },
            ],
        };

        let csv = "تاریخ,شرح تراکنش,بدهکار (ریال),بستانکار (ریال)\n1405/06/10,سفارش اسنپ‌فود,2500000,0\n1405/06/11,تسویه شاپرک زرین‌پال,0,40000000";
        let items = parse_iranian_bank_csv(csv, Some(&cat));
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].kind, "expense");
        assert_eq!(items[0].amount_toman, 250_000.0);
        assert_eq!(items[0].matched_category_id.as_deref(), Some("cat_food"));
        assert_eq!(items[1].kind, "income");
        assert_eq!(items[1].amount_toman, 4_000_000.0);
        assert_eq!(items[1].matched_category_id.as_deref(), Some("cat_sales"));

        // Verify card-to-card transfer pairing + dedup
        let req = BulkBatchRequest {
            raw_texts: vec![
                "بانک ملت\nبرداشت ۵۰,۰۰۰,۰۰۰ ریال\nتاریخ ۱۴۰۵/۰۶/۱۲".into(),
                "بانک ملت\nبرداشت ۵۰,۰۰۰,۰۰۰ ریال\nتاریخ ۱۴۰۵/۰۶/۱۲".into(), // exact duplicate!
                "بانک سامان\nواریز ۵۰,۰۰۰,۰۰۰ ریال\nتاریخ ۱۴۰۵/۰۶/۱۲".into(),  // matching transfer leg!
            ],
            csv_content: None,
            images: Vec::new(),
        };
        let rep = process_bulk_batch(&req, Some(&cat), &HashSet::new());
        assert_eq!(rep.duplicates_removed, 1);
        assert_eq!(rep.transfers_paired, 1);
        assert_eq!(rep.organized_count, 1);
        assert_eq!(rep.items[0].kind, "transfer");
        assert_eq!(rep.items[0].matched_account_id.as_deref(), Some("acc_mellat"));
        assert_eq!(rep.items[0].matched_to_account_id.as_deref(), Some("acc_saman"));
    }

    #[test]
    fn test_adversarial_iran_sms_50_achieves_100_percent() {
        let rep = run_adversarial_iran_sms_50();
        assert_eq!(rep["passed"].as_u64(), Some(50), "SMS-50 failures: {}", rep);
    }
}
