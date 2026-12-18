pub mod expr;
pub mod oracle;
pub mod solvers;

pub use expr::{eval_expression, format_number_f64, try_extract_and_eval_math, MathEvalResult};
pub use oracle::{
    execute_native_math_tool, native_math_tool_definitions, run_neuro_symbolic_oracle, OracleOutput,
};
pub use solvers::{
    all_44_iranian_standards, lookup_iranian_standard, solve_art140_and_cit, solve_breakeven,
    solve_depreciation_std11, solve_lease_std44, solve_loan_pmt, solve_npv_and_irr,
    solve_payroll_iran_1405, solve_vat_iran, solve_wac_lcnrv_std8, IranianStandardEntry,
    SolvedAccountingResult,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_128bit_math_zero_drift_and_persian() {
        // Classic IEEE-754 trap: 0.1 + 0.2 must be EXACTLY "0.3"
        let r1 = eval_expression("0.1 + 0.2").unwrap();
        assert_eq!(r1.formatted, "0.3");
        assert!(r1.exact_fixed_point);

        // Large Persian financial formula: (۴۵ میلیون + ۱۲.۵ میلیون) × ۱.۱۰ - ۳,۲۰۰,۰۰۰
        let r2 = eval_expression("(۴۵ میلیون + ۱۲.۵ میلیون) × ۱.۱۰ - ۳,۲۰۰,۰۰۰").unwrap();
        assert_eq!(r2.formatted, "60,050,000");

        // Persian percentage phrase: ۱۰ درصد از ۸۵ میلیون
        let r3 = eval_expression("۱۰ درصد از ۸۵ میلیون").unwrap();
        assert_eq!(r3.formatted, "8,500,000");

        // Transcendental + TVM built-ins
        let r4 = eval_expression("جذر ۶۲۵ بعلاوه ۲ به توان ۱۰").unwrap();
        assert_eq!(r4.formatted, "1,049");

        // Reverse VAT built-in
        let r5 = eval_expression("unvat(55000000)").unwrap();
        assert_eq!(r5.formatted, "50,000,000");
    }

    #[test]
    fn test_all_iranian_accounting_solvers_balanced_and_exact() {
        // 1. Reverse 10% VAT on 55,000,000 IRT -> Base 50M, VAT 5M
        let vat = solve_vat_iran(55_000_000.0, 10.0, true);
        assert_eq!(vat.numbers["base_irt"], 50_000_000.0);
        assert_eq!(vat.numbers["vat_irt"], 5_000_000.0);
        assert!(vat.journal_verification.as_ref().unwrap().valid);

        // 2. 1405 Payroll on 40,000,000 IRT -> balanced 5-line voucher
        let pay = solve_payroll_iran_1405(40_000_000.0, None);
        assert_eq!(pay.numbers["employee_sso_7pct_irt"], 2_800_000.0);
        assert_eq!(pay.numbers["employer_sso_23pct_irt"], 9_200_000.0);
        assert!(pay.journal_verification.as_ref().unwrap().valid);

        // 3. Std 44 Lease PV: 20M/mo, 24%/yr (2%/mo), 24 months
        let lease = solve_lease_std44(20_000_000.0, 24.0, 24);
        let pv = lease.numbers["present_value_irt"].as_f64().unwrap();
        assert!((pv - 378_278_514.0).abs() < 5.0, "Unexpected PV: {}", pv);
        assert!(lease.journal_verification.as_ref().unwrap().valid);

        // 4. Art. 140 Legal Reserve cap test: capital 100M (10% cap = 10M), existing 8M, pretax profit 200M (CIT 50M, Net 150M, 5%=7.5M -> capped at 2M!)
        let art = solve_art140_and_cit(200_000_000.0, 100_000_000.0, 8_000_000.0, 25.0);
        assert_eq!(art.numbers["corporate_tax_irt"], 50_000_000.0);
        assert_eq!(art.numbers["net_profit_irt"], 150_000_000.0);
        assert_eq!(art.numbers["legal_reserve_addition_irt"], 2_000_000.0);
        assert!(art.journal_verification.as_ref().unwrap().valid);

        // 5. Standard 8 WAC + LCNRV write-down
        let wac = solve_wac_lcnrv_std8(&[(100.0, 10_000.0), (100.0, 14_000.0)], 50.0, Some(10_500.0));
        assert_eq!(wac.numbers["wac_unit_cost_irt"], 12_000.0);
        assert_eq!(wac.numbers["cogs_irt"], 600_000.0);
        assert_eq!(wac.numbers["lcnrv_write_down_irt"], 225_000.0); // 150 units * (12000 - 10500)
        assert!(wac.journal_verification.as_ref().unwrap().valid);

        // 6. NPV & IRR exactness: [-100, 60, 60] -> IRR = 13.0662%
        let irr = solve_npv_and_irr(10.0, &[-100.0, 60.0, 60.0]);
        let irr_pct = irr.numbers["irr_pct"].as_f64().unwrap();
        assert!((irr_pct - 13.0662).abs() < 0.05, "Unexpected IRR: {}", irr_pct);

        // 7. All 44 Iranian Standards catalog integrity
        let all44 = all_44_iranian_standards();
        assert_eq!(all44.len(), 44);
        assert_eq!(all44.iter().filter(|s| s.status == "superseded").count(), 9);
    }

    #[test]
    fn test_neuro_symbolic_oracle_routing() {
        let o1 = run_neuro_symbolic_oracle("حساب کن (۴۵ میلیون + ۱۲.۵ میلیون) * ۱.۱۰ - ۳,۲۰۰,۰۰۰ چقدر میشه؟");
        assert!(o1.triggered);
        assert_eq!(o1.solver_used, "exact_math_128bit");
        assert!(o1.exact_answer_fa.contains("60,050,000"));

        let o2 = run_neuro_symbolic_oracle("حقوق ناخالص ۴۰ میلیون تومان با بیمه و مالیات ۱۴۰۵ چقدر خالص میشه؟");
        assert!(o2.triggered);
        assert_eq!(o2.solver_used, "iran_payroll_1405");

        let o3 = run_neuro_symbolic_oracle("مبلغ ۵۵ میلیون با ارزش افزوده ۱۰ درصد است اصلش چقدره؟");
        assert!(o3.triggered);
        assert_eq!(o3.solver_used, "iran_vat");
        assert!(o3.exact_answer_fa.contains("50,000,000"));

        let o4 = run_neuro_symbolic_oracle("استاندارد ۱۶ حسابداری ایران درباره چیه؟");
        assert!(o4.triggered);
        assert_eq!(o4.solver_used, "iranian_standard_16");
        assert!(o4.exact_answer_fa.contains("نرخ ارز"));
    }
}
