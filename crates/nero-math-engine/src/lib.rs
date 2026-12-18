pub mod algebra;
pub mod expr;
pub mod forensics;
pub mod nerobench;
pub mod oracle;
pub mod rag44;
pub mod reconcile;
pub mod solvers;

pub use algebra::{solve_linear_system, solve_quadratic, try_solve_persian_word_algebra, LinearSystemResult};
pub use expr::{eval_expression, format_number_f64, try_extract_and_eval_math, MathEvalResult};
pub use forensics::{
    analyze_benford_law, analyze_financial_health, detect_ledger_anomalies, format_jalali_ymd,
    jalali_to_jdn, jdn_to_jalali, parse_jalali_ymd_pub, solve_jalali_tax_penalty, AnomalyReport,
    BenfordAnalysisResult, FinancialHealthInput, FinancialHealthReport, JalaliTaxPenaltyResult,
};
pub use nerobench::{run_nerobench_ir_100, run_nerobench_ir_50, NeroBenchCaseResult, NeroBenchReport};
pub use oracle::{
    execute_native_math_tool, native_math_tool_definitions, run_neuro_symbolic_oracle, OracleOutput,
};
pub use rag44::{retrieve_relevant_standards, StandardSearchHit};
pub use reconcile::{
    reconcile_bank_vs_ledger, ReconEntry, ReconMatch, ReconciliationReport, SplitMatch,
};
pub use solvers::{
    all_44_iranian_standards, lookup_iranian_standard, solve_art131_freelance_tax_iran,
    solve_art140_and_cit, solve_breakeven, solve_contractor_invoice_iran,
    solve_deferred_tax_std35, solve_depreciation_std11, solve_fx_revaluation_std16,
    solve_inventory_compare_std8, solve_iran_eidi_and_severance, solve_lease_std44,
    solve_loan_pmt, solve_mirr_and_payback, solve_npv_and_irr, solve_payroll_iran_1405,
    solve_quarterly_vat_return_iran, solve_sayad_check_rasgiri, solve_std32_impairment_and_disposal,
    solve_std43_poc_contract, solve_std44_full_amortization_schedule, solve_vat_iran,
    solve_wac_lcnrv_std8, solve_wacc_and_dcf, IranianStandardEntry, SolvedAccountingResult,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nerobench_ir_50_achieves_100_percent() {
        let rep = run_nerobench_ir_50();
        let failed_names: Vec<String> = rep
            .cases
            .iter()
            .filter(|c| !c.passed)
            .map(|c| format!("#{} {}: {}", c.id, c.name, c.detail))
            .collect();
        assert_eq!(rep.total, 50);
        assert_eq!(rep.passed, 50, "NeroBench-IR-50 failures: {:?}", failed_names);

        let rep100 = run_nerobench_ir_100();
        let failed_100: Vec<String> = rep100
            .cases
            .iter()
            .filter(|c| !c.passed)
            .map(|c| format!("#{} {}: {}", c.id, c.name, c.detail))
            .collect();
        assert_eq!(rep100.total, 100);
        assert_eq!(rep100.passed, 100, "NeroBench-IR-100 failures: {:?}", failed_100);
    }

    #[test]
    fn test_neuro_symbolic_v3_oracle_routing() {
        let o1 = run_neuro_symbolic_oracle("(۱۰/۳) * ۳۰۰ میلیون");
        assert!(o1.triggered);
        assert!(o1.exact_answer_fa.contains("1,000,000,000"), "{}", o1.exact_answer_fa);

        let o2 = run_neuro_symbolic_oracle("صورت‌وضعیت پیمانکاری ۱۰۰ میلیون تومان ماده ۳۸ چقدر خالص میشه؟");
        assert!(o2.triggered);
        assert_eq!(o2.solver_used, "iran_contractor_invoice");
        assert!(o2.exact_answer_fa.contains("95,000,000"));

        let o3 = run_neuro_symbolic_oracle("2x + 3y = 140 ; x - y = 10");
        assert!(o3.triggered);
        assert_eq!(o3.solver_used, "linear_algebra_solver");
        assert!(o3.exact_answer_fa.contains("34") && o3.exact_answer_fa.contains("24"));
    }
}
