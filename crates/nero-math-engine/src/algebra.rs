use crate::expr::{format_number_f64, normalize_math_text};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearSystemResult {
    pub solvable: bool,
    pub variables: Vec<String>,
    pub solutions: Vec<f64>,
    pub max_residual: f64,
    pub summary_fa: String,
}

/// Exact Gaussian elimination with partial pivoting for NxN linear systems `A * x = b`.
pub fn solve_linear_system(a: &[Vec<f64>], b: &[f64], var_names: Option<&[String]>) -> LinearSystemResult {
    let n = b.len();
    let names: Vec<String> = (0..n)
        .map(|i| {
            var_names
                .and_then(|v| v.get(i))
                .cloned()
                .unwrap_or_else(|| match i {
                    0 => "x".into(),
                    1 => "y".into(),
                    2 => "z".into(),
                    k => format!("x{}", k + 1),
                })
        })
        .collect();

    if n == 0 || a.len() != n || a.iter().any(|r| r.len() != n) {
        return LinearSystemResult {
            solvable: false,
            variables: names,
            solutions: Vec::new(),
            max_residual: f64::INFINITY,
            summary_fa: "ماتریس ضرایب دستگاه معادلات نامعتبر یا غیرمربعی است.".into(),
        };
    }

    let mut mat: Vec<Vec<f64>> = a.to_vec();
    let mut rhs: Vec<f64> = b.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = mat[col][col].abs();
        for r in (col + 1)..n {
            if mat[r][col].abs() > max_val {
                max_val = mat[r][col].abs();
                pivot_row = r;
            }
        }
        if max_val < 1e-12 {
            return LinearSystemResult {
                solvable: false,
                variables: names,
                solutions: Vec::new(),
                max_residual: f64::INFINITY,
                summary_fa: "دستگاه معادلات خطی یکتا نیست (ماتریس تکین یا دارای بی‌نهایت/صفر جواب است).".into(),
            };
        }
        if pivot_row != col {
            mat.swap(pivot_row, col);
            rhs.swap(pivot_row, col);
        }

        let diag = mat[col][col];
        for r in (col + 1)..n {
            let factor = mat[r][col] / diag;
            if factor.abs() > 0.0 {
                for c in col..n {
                    mat[r][c] -= factor * mat[col][c];
                }
                rhs[r] -= factor * rhs[col];
            }
        }
    }

    let mut sol = vec![0.0f64; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..n {
            s -= mat[r][c] * sol[c];
        }
        sol[r] = s / mat[r][r];
    }

    // Verify exact residual ||A*sol - b||_inf
    let mut max_res = 0.0f64;
    for r in 0..n {
        let lhs: f64 = (0..n).map(|c| a[r][c] * sol[c]).sum();
        max_res = max_res.max((lhs - b[r]).abs());
    }

    let lines: Vec<String> = names
        .iter()
        .zip(sol.iter())
        .map(|(v, val)| format!("  • **{}** = **{}**", v, format_number_f64(*val)))
        .collect();

    LinearSystemResult {
        solvable: true,
        variables: names,
        solutions: sol,
        max_residual: max_res,
        summary_fa: format!(
            "📐 **حل دقیق دستگاه معادلات خطی (حذف گاوسی با محوریابی جزئی)**\n{}\n• حداکثر خطای باقیمانده (Residual): `{:.2e}`",
            lines.join("\n"),
            max_res
        ),
    }
}

/// Exact Quadratic Equation Solver (`a*x^2 + b*x + c = 0`)
pub fn solve_quadratic(a: f64, b: f64, c: f64) -> serde_json::Value {
    if a.abs() < 1e-15 {
        if b.abs() < 1e-15 {
            return json!({
                "solvable": false,
                "summary_fa": "ضرایب a و b هر دو صفر هستند؛ معادله معتبر نیست."
            });
        }
        let x = -c / b;
        return json!({
            "solvable": true,
            "degree": 1,
            "roots": [x],
            "summary_fa": format!("معادله خطی است: x = **{}**", format_number_f64(x))
        });
    }
    let delta = b * b - 4.0 * a * c;
    if delta < -1e-12 {
        let real = -b / (2.0 * a);
        let imag = (-delta).sqrt() / (2.0 * a);
        json!({
            "solvable": true,
            "discriminant": delta,
            "real_roots": false,
            "complex_roots": [format!("{:.4} + {:.4}i", real, imag), format!("{:.4} - {:.4}i", real, imag)],
            "summary_fa": format!("📐 معادله درجه دوم ریشه حقیقی ندارد (Δ = {} < 0)؛ ریشه‌های مختلط: {:.4} ± {:.4}i", format_number_f64(delta), real, imag)
        })
    } else if delta.abs() <= 1e-12 {
        let x = -b / (2.0 * a);
        json!({
            "solvable": true,
            "discriminant": 0.0,
            "real_roots": true,
            "roots": [x],
            "summary_fa": format!("📐 ریشه مضاعف معادله درجه دوم (Δ = 0): **x = {}**", format_number_f64(x))
        })
    } else {
        let sq = delta.sqrt();
        let x1 = (-b + sq) / (2.0 * a);
        let x2 = (-b - sq) / (2.0 * a);
        json!({
            "solvable": true,
            "discriminant": delta,
            "real_roots": true,
            "roots": [x1, x2],
            "summary_fa": format!(
                "📐 **حل دقیق معادله درجه دوم** (Δ = {}):\n• **x₁ = {}**\n• **x₂ = {}**",
                format_number_f64(delta), format_number_f64(x1), format_number_f64(x2)
            )
        })
    }
}

fn parse_coeff_before_var(side: &str, var: char) -> f64 {
    let compact: String = side.chars().filter(|c| !c.is_whitespace()).collect();
    let mut sum = 0.0;
    let chars: Vec<char> = compact.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == var {
            // Walk left to find sign and numeric coefficient
            let mut j = i;
            while j > 0 && (chars[j - 1].is_ascii_digit() || chars[j - 1] == '.' || chars[j - 1] == ',') {
                j -= 1;
            }
            let sign = if j > 0 && chars[j - 1] == '-' { -1.0 } else { 1.0 };
            let raw_num: String = chars[j..i].iter().filter(|&&c| c != ',').collect();
            let val = if raw_num.is_empty() { 1.0 } else { raw_num.parse::<f64>().unwrap_or(1.0) };
            sum += sign * val;
        }
        i += 1;
    }
    sum
}

/// Automatically detects and solves 2-variable linear equations (`2x + 3y = 140 ; x - y = 10`)
/// OR Persian sum+percentage word problems (`جمع دو درآمد ۴۲۰ میلیون و اولی ۴۰ درصد بیشتر از دومی`).
pub fn try_solve_persian_word_algebra(text: &str) -> Option<LinearSystemResult> {
    let norm = normalize_math_text(text);
    // Pattern A: Two explicit equations containing `x` and `y` separated by `;`, `و`, or newline
    if norm.contains('x') && norm.contains('y') && norm.matches('=').count() >= 2 {
        let eqs: Vec<&str> = norm
            .split(|c| c == ';' || c == '\n' || c == '؛')
            .filter(|p| p.contains('='))
            .collect();
        let eqs = if eqs.len() < 2 && norm.contains(" و ") {
            norm.split(" و ").filter(|p| p.contains('=')).collect()
        } else {
            eqs
        };
        if eqs.len() >= 2 {
            let mut a_mat = Vec::new();
            let mut b_vec = Vec::new();
            for eq in eqs.iter().take(2) {
                let (lhs, rhs) = eq.split_once('=')?;
                let ax = parse_coeff_before_var(lhs, 'x');
                let ay = parse_coeff_before_var(lhs, 'y');
                let rhs_clean: String = rhs.chars().filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
                let rhs_val: f64 = rhs_clean.parse().ok()?;
                a_mat.push(vec![ax, ay]);
                b_vec.push(rhs_val);
            }
            let res = solve_linear_system(&a_mat, &b_vec, Some(&["x".into(), "y".into()]));
            if res.solvable {
                return Some(res);
            }
        }
    }

    // Pattern B: Persian sum + percentage ratio word problem ("جمع دو ... S و اولی P% بیشتر/کمتر از دومی")
    if (text.contains("جمع دو") || text.contains("مجموع دو"))
        && (text.contains("بیشتر از") || text.contains("کمتر از"))
        && text.contains("دومی")
    {
        // Evaluate any scaled numbers in normalized text
        let tokens: Vec<String> = norm.split_whitespace().map(|s| s.to_string()).collect();
        let mut extracted = Vec::new();
        let mut idx = 0;
        while idx < tokens.len() {
            let clean_num: String = tokens[idx].chars().filter(|c| c.is_ascii_digit() || *c == '.').collect();
            if let Ok(mut v) = clean_num.parse::<f64>() {
                if idx + 2 < tokens.len() && tokens[idx + 1] == "*" {
                    if let Ok(mult) = tokens[idx + 2].parse::<f64>() {
                        v *= mult;
                        idx += 2;
                    }
                }
                extracted.push(v);
            }
            idx += 1;
        }
        if extracted.len() >= 2 {
            let sum_val = extracted.iter().copied().fold(0.0f64, f64::max);
            let pct_val = extracted.iter().copied().find(|&v| v > 0.0 && v <= 500.0 && (v - sum_val).abs() > 1.0)?;
            let ratio = if text.contains("بیشتر از") {
                1.0 + pct_val / 100.0
            } else {
                (1.0 - pct_val / 100.0).max(0.01)
            };
            // x + y = sum_val ; x - ratio * y = 0
            let res = solve_linear_system(
                &[vec![1.0, 1.0], vec![1.0, -ratio]],
                &[sum_val, 0.0],
                Some(&["مقدار اول (x)".into(), "مقدار دوم (y)".into()]),
            );
            if res.solvable {
                return Some(res);
            }
        }
    }

    None
}
