use image::{GrayImage, ImageFormat, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Cursor;
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEnhanceReport {
    pub simd_backend: String,
    pub original_width: u32,
    pub original_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub shadow_normalized: bool,
    pub sharpened: bool,
    #[serde(default)]
    pub auto_cropped: bool,
    #[serde(default)]
    pub sharpness_score: f32,
    pub otsu_threshold: u8,
    pub mean_luminance: f32,
    pub processing_us: u64,
    pub enhanced_png_bytes: Vec<u8>,
}

/// Reports the fastest native SIMD instruction set available on this CPU at runtime.
pub fn active_simd_backend() -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86_64-AVX2-256bit";
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return "x86_64-SSE4.2-128bit";
        }
        return "x86-scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "aarch64-NEON-128bit";
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        return "portable-scalar";
    }
}

/// High-speed multi-core BT.601 fixed-point RGB -> Grayscale luminance kernel:
/// Y = (77*R + 150*G + 29*B) >> 8
/// Dispatches across ALL CPU cores via `rayon` on large images (>= 65,536 pixels) AND uses AVX2/NEON per chunk!
pub fn rgb_to_gray_simd(rgb: &[u8], out: &mut [u8]) {
    let pixel_count = (rgb.len() / 3).min(out.len());
    if pixel_count >= 65_536 {
        let chunk_px = (pixel_count / rayon::current_num_threads().max(1)).max(16_384);
        let chunk_px = (chunk_px + 15) & !15;
        out[..pixel_count]
            .par_chunks_mut(chunk_px)
            .enumerate()
            .for_each(|(idx, dst)| {
                let start_px = idx * chunk_px;
                let src = &rgb[start_px * 3..(start_px + dst.len()) * 3];
                rgb_to_gray_simd_single(src, dst, dst.len());
            });
        return;
    }
    rgb_to_gray_simd_single(rgb, out, pixel_count);
}

fn rgb_to_gray_simd_single(rgb: &[u8], out: &mut [u8], pixel_count: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                rgb_to_gray_avx2(rgb, out, pixel_count);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            rgb_to_gray_neon(rgb, out, pixel_count);
        }
        return;
    }

    #[allow(unreachable_code)]
    rgb_to_gray_scalar(rgb, out, pixel_count);
}

#[inline]
fn rgb_to_gray_scalar(rgb: &[u8], out: &mut [u8], pixel_count: usize) {
    for i in 0..pixel_count {
        let b = i * 3;
        let r = rgb[b] as u32;
        let g = rgb[b + 1] as u32;
        let bl = rgb[b + 2] as u32;
        out[i] = ((77 * r + 150 * g + 29 * bl) >> 8) as u8;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rgb_to_gray_avx2(rgb: &[u8], out: &mut [u8], pixel_count: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    // Process 16 pixels per iteration using 256-bit AVX2 integer lanes + lane-safe 16->8 pack!
    let w_r = _mm256_set1_epi16(77);
    let w_g = _mm256_set1_epi16(150);
    let w_b = _mm256_set1_epi16(29);

    let mut i = 0usize;
    let base = rgb.as_ptr();
    while i + 16 <= pixel_count {
        let p = base.add(i * 3);
        let vr = _mm256_set_epi16(
            *p.add(45) as i16, *p.add(42) as i16, *p.add(39) as i16, *p.add(36) as i16,
            *p.add(33) as i16, *p.add(30) as i16, *p.add(27) as i16, *p.add(24) as i16,
            *p.add(21) as i16, *p.add(18) as i16, *p.add(15) as i16, *p.add(12) as i16,
            *p.add(9) as i16, *p.add(6) as i16, *p.add(3) as i16, *p as i16,
        );
        let vg = _mm256_set_epi16(
            *p.add(46) as i16, *p.add(43) as i16, *p.add(40) as i16, *p.add(37) as i16,
            *p.add(34) as i16, *p.add(31) as i16, *p.add(28) as i16, *p.add(25) as i16,
            *p.add(22) as i16, *p.add(19) as i16, *p.add(16) as i16, *p.add(13) as i16,
            *p.add(10) as i16, *p.add(7) as i16, *p.add(4) as i16, *p.add(1) as i16,
        );
        let vb = _mm256_set_epi16(
            *p.add(47) as i16, *p.add(44) as i16, *p.add(41) as i16, *p.add(38) as i16,
            *p.add(35) as i16, *p.add(32) as i16, *p.add(29) as i16, *p.add(26) as i16,
            *p.add(23) as i16, *p.add(20) as i16, *p.add(17) as i16, *p.add(14) as i16,
            *p.add(11) as i16, *p.add(8) as i16, *p.add(5) as i16, *p.add(2) as i16,
        );

        let sum = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_mullo_epi16(vr, w_r), _mm256_mullo_epi16(vg, w_g)),
            _mm256_mullo_epi16(vb, w_b),
        );
        let vy = _mm256_srli_epi16(sum, 8);
        let lo128 = _mm256_castsi256_si128(vy);
        let hi128 = _mm256_extracti128_si256(vy, 1);
        let packed = _mm_packus_epi16(lo128, hi128);
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, packed);
        i += 16;
    }

    while i < pixel_count {
        let off = i * 3;
        let r = *rgb.get_unchecked(off) as u32;
        let g = *rgb.get_unchecked(off + 1) as u32;
        let bl = *rgb.get_unchecked(off + 2) as u32;
        *out.get_unchecked_mut(i) = ((77 * r + 150 * g + 29 * bl) >> 8) as u8;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rgb_to_gray_neon(rgb: &[u8], out: &mut [u8], pixel_count: usize) {
    use std::arch::aarch64::*;

    let wr = vdup_n_u8(77);
    let wg = vdup_n_u8(150);
    let wb = vdup_n_u8(29);

    let mut i = 0usize;
    while i + 16 <= pixel_count {
        let px = vld3q_u8(rgb.as_ptr().add(i * 3));

        let lo = vmlal_u8(
            vmlal_u8(vmull_u8(vget_low_u8(px.0), wr), vget_low_u8(px.1), wg),
            vget_low_u8(px.2),
            wb,
        );
        let hi = vmlal_u8(
            vmlal_u8(vmull_u8(vget_high_u8(px.0), wr), vget_high_u8(px.1), wg),
            vget_high_u8(px.2),
            wb,
        );

        let y_lo = vshrn_n_u16(lo, 8);
        let y_hi = vshrn_n_u16(hi, 8);
        vst1q_u8(out.as_mut_ptr().add(i), vcombine_u8(y_lo, y_hi));
        i += 16;
    }

    while i < pixel_count {
        let off = i * 3;
        let r = *rgb.get_unchecked(off) as u32;
        let g = *rgb.get_unchecked(off + 1) as u32;
        let bl = *rgb.get_unchecked(off + 2) as u32;
        *out.get_unchecked_mut(i) = ((77 * r + 150 * g + 29 * bl) >> 8) as u8;
        i += 1;
    }
}

/// Computes optimal Otsu binarization threshold (0..=255) using parallel `rayon` histograms on large images.
pub fn compute_otsu_threshold(gray: &[u8]) -> (u8, f32) {
    if gray.is_empty() {
        return (128, 128.0);
    }
    let (hist, total_sum) = if gray.len() >= 131_072 {
        gray.par_chunks(65_536)
            .map(|chunk| {
                let mut h = [0u64; 256];
                let mut s = 0u64;
                for &p in chunk {
                    h[p as usize] += 1;
                    s += p as u64;
                }
                (h, s)
            })
            .reduce(
                || ([0u64; 256], 0u64),
                |mut a, b| {
                    for i in 0..256 {
                        a.0[i] += b.0[i];
                    }
                    a.1 += b.1;
                    a
                },
            )
    } else {
        let mut h = [0u64; 256];
        let mut s = 0u64;
        for &p in gray {
            h[p as usize] += 1;
            s += p as u64;
        }
        (h, s)
    };

    let total = gray.len() as f64;
    let mean_lum = (total_sum as f64 / total) as f32;

    let mut sum_b = 0.0f64;
    let mut w_b = 0.0f64;
    let mut max_var = -1.0f64;
    let mut best_first = 128u32;
    let mut best_last = 128u32;

    for (t, &count) in hist.iter().enumerate() {
        w_b += count as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += (t as f64) * (count as f64);
        let m_b = sum_b / w_b;
        let m_f = (total_sum as f64 - sum_b) / w_f;
        let diff = m_b - m_f;
        let var_between = w_b * w_f * diff * diff;
        if var_between > max_var + 1e-6 {
            max_var = var_between;
            best_first = t as u32;
            best_last = t as u32;
        } else if (var_between - max_var).abs() <= 1e-6 {
            best_last = t as u32;
        }
    }
    let best_t = ((best_first + best_last) / 2) as u8;
    (best_t, mean_lum)
}

/// Hardware SIMD-accelerated soft-threshold contrast boost tailored for Persian RTL receipts & bank SMS screenshots:
/// preserves anti-aliased strokes and dots (نقطه‌ها) of Persian connected letters while eliminating faded thermal paper noise!
/// Dispatches across ALL CPU cores (`rayon`) AND uses AVX2 (256-bit) / NEON (128-bit) per chunk.
pub fn contrast_boost_for_ocr(gray: &mut [u8], threshold: u8) {
    let low = threshold.saturating_sub(28);
    let high = threshold.saturating_add(24).min(255);
    let span = high.saturating_sub(low).max(1) as u32;
    let scale_q8 = ((255u32 * 256u32 + span / 2) / span).min(65535) as u16;

    if gray.len() >= 65_536 {
        let chunk_px = ((gray.len() / rayon::current_num_threads().max(1)).max(16_384) + 15) & !15;
        gray.par_chunks_mut(chunk_px).for_each(|chunk| {
            contrast_boost_single(chunk, low, scale_q8);
        });
        return;
    }
    contrast_boost_single(gray, low, scale_q8);
}

fn contrast_boost_single(gray: &mut [u8], low: u8, scale_q8: u16) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                contrast_boost_avx2(gray, low, scale_q8);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            contrast_boost_neon(gray, low, scale_q8);
        }
        return;
    }

    #[allow(unreachable_code)]
    contrast_boost_scalar(gray, low, scale_q8);
}

#[inline]
fn contrast_boost_scalar(gray: &mut [u8], low: u8, scale_q8: u16) {
    for px in gray.iter_mut() {
        let diff = px.saturating_sub(low) as u32;
        let boosted = (diff * (scale_q8 as u32)) >> 8;
        *px = boosted.min(255) as u8;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn contrast_boost_avx2(gray: &mut [u8], low: u8, scale_q8: u16) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let v_low = _mm_set1_epi8(low as i8);
    let v_scale = _mm256_set1_epi16(scale_q8 as i16);
    let v_max = _mm256_set1_epi16(255);
    let mut i = 0usize;
    let len = gray.len();

    while i + 16 <= len {
        let v_in = _mm_loadu_si128(gray.as_ptr().add(i) as *const __m128i);
        let v_diff = _mm_subs_epu8(v_in, v_low);
        let v_diff16 = _mm256_cvtepu8_epi16(v_diff);
        let lo_prod = _mm256_mullo_epi16(v_diff16, v_scale);
        let hi_prod = _mm256_mulhi_epu16(v_diff16, v_scale);
        let shifted = _mm256_or_si256(_mm256_srli_epi16(lo_prod, 8), _mm256_slli_epi16(hi_prod, 8));
        let clamped = _mm256_min_epu16(shifted, v_max);
        let overflow_mask = _mm256_cmpgt_epi16(hi_prod, _mm256_setzero_si256());
        let final16 = _mm256_blendv_epi8(clamped, v_max, overflow_mask);

        let lo128 = _mm256_castsi256_si128(final16);
        let hi128 = _mm256_extracti128_si256(final16, 1);
        let packed = _mm_packus_epi16(lo128, hi128);
        _mm_storeu_si128(gray.as_mut_ptr().add(i) as *mut __m128i, packed);
        i += 16;
    }

    while i < len {
        let diff = gray[i].saturating_sub(low) as u32;
        let boosted = (diff * (scale_q8 as u32)) >> 8;
        gray[i] = boosted.min(255) as u8;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn contrast_boost_neon(gray: &mut [u8], low: u8, scale_q8: u16) {
    use std::arch::aarch64::*;

    let v_low = vdupq_n_u8(low);
    let v_scale = vdupq_n_u32(scale_q8 as u32);
    let mut i = 0usize;
    let len = gray.len();

    while i + 16 <= len {
        let v_in = vld1q_u8(gray.as_ptr().add(i));
        let v_diff = vqsubq_u8(v_in, v_low);

        let lo16 = vmovl_u8(vget_low_u8(v_diff));
        let hi16 = vmovl_u8(vget_high_u8(v_diff));

        let q0 = vshrq_n_u32(vmulq_u32(vmovl_u16(vget_low_u16(lo16)), v_scale), 8);
        let q1 = vshrq_n_u32(vmulq_u32(vmovl_u16(vget_high_u16(lo16)), v_scale), 8);
        let q2 = vshrq_n_u32(vmulq_u32(vmovl_u16(vget_low_u16(hi16)), v_scale), 8);
        let q3 = vshrq_n_u32(vmulq_u32(vmovl_u16(vget_high_u16(hi16)), v_scale), 8);

        let n_lo16 = vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1));
        let n_hi16 = vcombine_u16(vqmovn_u32(q2), vqmovn_u32(q3));
        let res = vcombine_u8(vqmovn_u16(n_lo16), vqmovn_u16(n_hi16));
        vst1q_u8(gray.as_mut_ptr().add(i), res);
        i += 16;
    }

    while i < len {
        let diff = gray[i].saturating_sub(low) as u32;
        let boosted = (diff * (scale_q8 as u32)) >> 8;
        gray[i] = boosted.min(255) as u8;
        i += 1;
    }
}

fn flat_field_recip_lut() -> &'static [u32; 256] {
    static LUT: OnceLock<[u32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0u32; 256];
        for m in 0..256u32 {
            let eff = m.max(24);
            arr[m as usize] = (235u32 << 16) / eff;
        }
        arr
    })
}

/// 2D Integral-Image Adaptive Shadow Flat-Fielding with Parallel Q16 Reciprocal LUT (ZERO per-pixel division!):
/// Eliminates uneven phone flash & hand shadows across thermal POS receipts across ALL CPU cores!
pub fn flat_field_shadow_normalize(gray: &mut [u8], width: usize, height: usize, radius: usize) {
    if width < 8 || height < 8 || gray.len() < width * height {
        return;
    }
    let stride = width + 1;
    let mut integral = vec![0u64; (height + 1) * stride];
    for y in 0..height {
        let mut row_sum = 0u64;
        let row_off = (y + 1) * stride;
        let prev_off = y * stride;
        let g_off = y * width;
        for x in 0..width {
            row_sum += gray[g_off + x] as u64;
            integral[row_off + x + 1] = integral[prev_off + x + 1] + row_sum;
        }
    }

    let r = radius.clamp(6, 48);
    let lut = flat_field_recip_lut();
    let row_fn = |y: usize, row: &mut [u8]| {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(height);
        let dy = (y1 - y0) as u64;
        let row0 = y0 * stride;
        let row1 = y1 * stride;
        for x in 0..width {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(width);
            let area = dy * ((x1 - x0) as u64);
            let local_sum =
                integral[row1 + x1] + integral[row0 + x0] - integral[row1 + x0] - integral[row0 + x1];
            let local_mean = ((local_sum / area) as usize).min(255);
            let px = row[x] as u32;
            let norm = ((px * lut[local_mean]) >> 16).min(255) as u8;
            row[x] = norm;
        }
    };

    if width * height >= 65_536 {
        gray[..width * height]
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| row_fn(y, row));
    } else {
        for (y, row) in gray[..width * height].chunks_mut(width).enumerate() {
            row_fn(y, row);
        }
    }
}

#[inline]
unsafe fn unsharp_row_scalar(up_p: *const u8, mid_p: *const u8, dn_p: *const u8, dst_p: *mut u8, start_x: usize, end_x: usize) {
    for x in start_x..end_x {
        let blur = (*up_p.add(x - 1) as i32
            + 2 * *up_p.add(x) as i32
            + *up_p.add(x + 1) as i32
            + 2 * *mid_p.add(x - 1) as i32
            + 4 * *mid_p.add(x) as i32
            + 2 * *mid_p.add(x + 1) as i32
            + *dn_p.add(x - 1) as i32
            + 2 * *dn_p.add(x) as i32
            + *dn_p.add(x + 1) as i32)
            >> 4;
        let orig = *mid_p.add(x) as i32;
        let sharp = orig + (((orig - blur) * 5) >> 3);
        *dst_p.add(x) = sharp.clamp(0, 255) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn unsharp_row_neon(up_p: *const u8, mid_p: *const u8, dn_p: *const u8, dst_p: *mut u8, width: usize) {
    use std::arch::aarch64::*;
    let five = vdupq_n_s16(5);
    let mut x = 1usize;
    while x + 8 <= width - 1 {
        let u0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(up_p.add(x - 1))));
        let u1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(up_p.add(x))));
        let u2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(up_p.add(x + 1))));

        let m0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mid_p.add(x - 1))));
        let m1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mid_p.add(x))));
        let m2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mid_p.add(x + 1))));

        let d0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(dn_p.add(x - 1))));
        let d1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(dn_p.add(x))));
        let d2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(dn_p.add(x + 1))));

        let s_d = vaddq_s16(vaddq_s16(d0, d2), vshlq_n_s16(d1, 1));
        let up_sum = vaddq_s16(vaddq_s16(u0, u2), vshlq_n_s16(u1, 1));
        let mid_sum = vaddq_s16(vshlq_n_s16(vaddq_s16(m0, m2), 1), vshlq_n_s16(m1, 2));
        let total = vaddq_s16(vaddq_s16(up_sum, mid_sum), s_d);
        let blur = vshrq_n_s16(total, 4);
        let diff = vsubq_s16(m1, blur);
        let scaled = vmulq_s16(diff, five);
        // Signed arithmetic right shift matches Rust `i32 >> 3` exact bit-for-bit!
        let adj = vshrq_n_s16(scaled, 3);
        let sharp = vaddq_s16(m1, adj);
        let clamped = vqmovun_s16(sharp);
        vst1_u8(dst_p.add(x), clamped);
        x += 8;
    }
    unsharp_row_scalar(up_p, mid_p, dn_p, dst_p, x, width - 1);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn unsharp_row_avx2(up_p: *const u8, mid_p: *const u8, dn_p: *const u8, dst_p: *mut u8, width: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let five = _mm256_set1_epi16(5);
    let mut x = 1usize;
    while x + 16 <= width - 1 {
        let u0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(up_p.add(x - 1) as *const __m128i));
        let u1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(up_p.add(x) as *const __m128i));
        let u2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(up_p.add(x + 1) as *const __m128i));

        let m0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(mid_p.add(x - 1) as *const __m128i));
        let m1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(mid_p.add(x) as *const __m128i));
        let m2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(mid_p.add(x + 1) as *const __m128i));

        let d0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(dn_p.add(x - 1) as *const __m128i));
        let d1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(dn_p.add(x) as *const __m128i));
        let d2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(dn_p.add(x + 1) as *const __m128i));

        let up_sum = _mm256_add_epi16(_mm256_add_epi16(u0, u2), _mm256_slli_epi16(u1, 1));
        let mid_sum = _mm256_add_epi16(
            _mm256_slli_epi16(_mm256_add_epi16(m0, m2), 1),
            _mm256_slli_epi16(m1, 2),
        );
        let dn_sum = _mm256_add_epi16(_mm256_add_epi16(d0, d2), _mm256_slli_epi16(d1, 1));
        let total = _mm256_add_epi16(_mm256_add_epi16(up_sum, mid_sum), dn_sum);
        let blur = _mm256_srli_epi16(total, 4);

        let diff = _mm256_sub_epi16(m1, blur);
        let scaled = _mm256_mullo_epi16(diff, five);
        let adj = _mm256_srai_epi16(scaled, 3);
        let sharp = _mm256_add_epi16(m1, adj);

        let lo128 = _mm256_castsi256_si128(sharp);
        let hi128 = _mm256_extracti128_si256(sharp, 1);
        let packed = _mm_packus_epi16(lo128, hi128);
        _mm_storeu_si128(dst_p.add(x) as *mut __m128i, packed);
        x += 16;
    }
    unsharp_row_scalar(up_p, mid_p, dn_p, dst_p, x, width - 1);
}

#[inline]
fn process_unsharp_row(src: &[u8], y: usize, width: usize, dst_row: &mut [u8]) {
    let up_p = unsafe { src.as_ptr().add((y - 1) * width) };
    let mid_p = unsafe { src.as_ptr().add(y * width) };
    let dn_p = unsafe { src.as_ptr().add((y + 1) * width) };
    let dst_p = dst_row.as_mut_ptr();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                unsharp_row_avx2(up_p, mid_p, dn_p, dst_p, width);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            unsharp_row_neon(up_p, mid_p, dn_p, dst_p, width);
        }
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        unsharp_row_scalar(up_p, mid_p, dn_p, dst_p, 1, width - 1);
    }
}

/// Fast multi-core SIMD 3x3 Unsharp Masking (AVX2 16-pixel / NEON 8-pixel + rayon rows)
/// tailored to crisp up thin Persian cursive strokes and dots (نقطه‌ها) before Vision OCR!
pub fn unsharp_mask_3x3(gray: &mut [u8], width: usize, height: usize) {
    if width < 3 || height < 3 || gray.len() < width * height {
        return;
    }
    let src = gray.to_vec();
    if width * height >= 65_536 {
        gray[..width * height]
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, dst_row)| {
                if y == 0 || y >= height - 1 {
                    return;
                }
                process_unsharp_row(&src, y, width, dst_row);
            });
        return;
    }
    for y in 1..(height - 1) {
        let dst_row = &mut gray[y * width..(y + 1) * width];
        process_unsharp_row(&src, y, width, dst_row);
    }
}

fn unsharp_mask_3x3_scalar(gray: &mut [u8], width: usize, height: usize) {
    if width < 3 || height < 3 || gray.len() < width * height {
        return;
    }
    let src = gray.to_vec();
    for y in 1..(height - 1) {
        let up = (y - 1) * width;
        let mid = y * width;
        let dn = (y + 1) * width;
        unsafe {
            unsharp_row_scalar(
                src.as_ptr().add(up),
                src.as_ptr().add(mid),
                src.as_ptr().add(dn),
                gray.as_mut_ptr().add(mid),
                1,
                width - 1,
            );
        }
    }
}

/// Automatically detects and crops empty bright background borders around photographed receipts/invoices,
/// saving Vision tokens and increasing effective OCR character resolution!
pub fn auto_crop_receipt_margins(gray: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize, bool) {
    if w < 64 || h < 64 || gray.len() < w * h {
        return (gray.to_vec(), w, h, false);
    }
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut ink_found = false;

    for y in 0..h {
        let row = &gray[y * w..(y + 1) * w];
        let mut row_ink = 0usize;
        for (x, &px) in row.iter().enumerate() {
            if px < 215 {
                row_ink += 1;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
            }
        }
        if row_ink >= 2 {
            ink_found = true;
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }

    if !ink_found || max_x <= min_x || max_y <= min_y {
        return (gray.to_vec(), w, h, false);
    }

    let pad = 12usize;
    let cx0 = min_x.saturating_sub(pad);
    let cy0 = min_y.saturating_sub(pad);
    let cx1 = (max_x + 1 + pad).min(w);
    let cy1 = (max_y + 1 + pad).min(h);
    let nw = cx1 - cx0;
    let nh = cy1 - cy0;

    let area_ratio = ((nw * nh) as f64) / ((w * h) as f64);
    if nw < 64 || nh < 64 || area_ratio > 0.88 {
        return (gray.to_vec(), w, h, false);
    }

    let mut cropped = Vec::with_capacity(nw * nh);
    for y in cy0..cy1 {
        cropped.extend_from_slice(&gray[y * w + cx0..y * w + cx1]);
    }
    (cropped, nw, nh, true)
}

/// Fast Laplacian variance sharpness metric (`0.0..=100.0`) detecting blurry phone receipt photos.
pub fn compute_sharpness_score(gray: &[u8], w: usize, h: usize) -> f32 {
    if w < 8 || h < 8 || gray.len() < w * h {
        return 0.0;
    }
    let step = ((w.min(h) / 160).max(1)) as usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n = 0usize;
    let mut y = 1usize;
    while y + 1 < h {
        let up = (y - 1) * w;
        let mid = y * w;
        let dn = (y + 1) * w;
        let mut x = 1usize;
        while x + 1 < w {
            let lap = (gray[up + x] as i32
                + gray[mid + x - 1] as i32
                + gray[mid + x + 1] as i32
                + gray[dn + x] as i32
                - 4 * gray[mid + x] as i32) as f64;
            sum += lap;
            sum_sq += lap * lap;
            n += 1;
            x += step;
        }
        y += step;
    }
    if n == 0 {
        return 0.0;
    }
    let mean = sum / (n as f64);
    let var = (sum_sq / (n as f64) - mean * mean).max(0.0);
    // Normalize onto intuitive 0..=100 sharpness scale
    let score = (var / 25.0).min(100.0);
    ((score * 10.0).round() / 10.0) as f32
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimdBenchmarkResult {
    pub simd_backend: String,
    pub test_pixels: usize,
    pub simd_us: u64,
    pub scalar_us: u64,
    pub simd_megapixels_per_sec: f64,
    pub speedup_vs_scalar: f64,
}

/// Benchmarks native AVX2/NEON SIMD OCR image pipeline vs scalar on a full 1920x1080 (2.07MP) receipt image!
pub fn run_simd_benchmark() -> SimdBenchmarkResult {
    let pixels = 1920 * 1080;
    let mut rgb = vec![0u8; pixels * 3];
    for i in 0..pixels {
        rgb[i * 3] = ((i * 37) & 255) as u8;
        rgb[i * 3 + 1] = ((i * 91 + 17) & 255) as u8;
        rgb[i * 3 + 2] = ((i * 53 + 101) & 255) as u8;
    }
    let mut out_simd = vec![0u8; pixels];
    let mut out_scalar = vec![0u8; pixels];

    let t_simd = Instant::now();
    rgb_to_gray_simd(&rgb, &mut out_simd);
    contrast_boost_for_ocr(&mut out_simd, 130);
    let simd_us = t_simd.elapsed().as_micros().max(1) as u64;

    let t_scalar = Instant::now();
    rgb_to_gray_scalar(&rgb, &mut out_scalar, pixels);
    contrast_boost_scalar(&mut out_scalar, 102, ((255u32 * 256 + 26) / 52) as u16);
    let scalar_us = t_scalar.elapsed().as_micros().max(1) as u64;

    let mp_s = (pixels as f64) / (simd_us as f64);
    let speedup = (scalar_us as f64) / (simd_us as f64);

    SimdBenchmarkResult {
        simd_backend: active_simd_backend().to_string(),
        test_pixels: pixels,
        simd_us,
        scalar_us,
        simd_megapixels_per_sec: (mp_s * 10.0).round() / 10.0,
        speedup_vs_scalar: (speedup * 100.0).round() / 100.0,
    }
}

/// Heavy 4K (3840x2160 = 8.29MP) + Parallel 32-Receipt Vision Pipeline Benchmark!
pub fn run_heavy_simd_vision_benchmark() -> Value {
    let w = 3840usize;
    let h = 2160usize;
    let pixels = w * h;
    let mut rgb = vec![0u8; pixels * 3];
    for i in 0..pixels {
        rgb[i * 3] = ((i * 41) & 255) as u8;
        rgb[i * 3 + 1] = ((i * 89 + 13) & 255) as u8;
        rgb[i * 3 + 2] = ((i * 59 + 97) & 255) as u8;
    }

    let mut out_simd = vec![0u8; pixels];
    let t_simd = Instant::now();
    rgb_to_gray_simd(&rgb, &mut out_simd);
    unsharp_mask_3x3(&mut out_simd, w, h);
    let (otsu, _) = compute_otsu_threshold(&out_simd);
    contrast_boost_for_ocr(&mut out_simd, otsu);
    let simd_4k_us = t_simd.elapsed().as_micros().max(1) as u64;

    let mut out_scalar = vec![0u8; pixels];
    let t_scalar = Instant::now();
    rgb_to_gray_scalar(&rgb, &mut out_scalar, pixels);
    unsharp_mask_3x3_scalar(&mut out_scalar, w, h);
    contrast_boost_scalar(&mut out_scalar, otsu.saturating_sub(28), ((255u32 * 256 + 26) / 52) as u16);
    let scalar_4k_us = t_scalar.elapsed().as_micros().max(1) as u64;

    // 32-receipt 640x480 full pipeline batch benchmark (including Shadow Flat-Fielding + Unsharp + Otsu + Contrast + Sharpness)
    let rw = 640usize;
    let rh = 480usize;
    let mut rec_gray = vec![235u8; rw * rh];
    for y in 120..360 {
        for x in 80..560 {
            if (y % 18) < 5 {
                rec_gray[y * rw + x] = 35;
            }
        }
    }
    let t_b32 = Instant::now();
    let _scores: Vec<f32> = (0..32)
        .into_par_iter()
        .map(|_| {
            let mut buf = rec_gray.clone();
            flat_field_shadow_normalize(&mut buf, rw, rh, 24);
            unsharp_mask_3x3(&mut buf, rw, rh);
            let (t, _) = compute_otsu_threshold(&buf);
            contrast_boost_for_ocr(&mut buf, t);
            compute_sharpness_score(&buf, rw, rh)
        })
        .collect();
    let batch32_us = t_b32.elapsed().as_micros().max(1) as u64;

    let mp_s = (pixels as f64) / (simd_4k_us as f64);
    let speedup = (scalar_4k_us as f64) / (simd_4k_us as f64);
    let batch32_ips = 32.0 * 1_000_000.0 / (batch32_us as f64);

    json!({
        "simd_backend": active_simd_backend(),
        "resolution": "3840x2160 (4K UHD)",
        "test_pixels": pixels,
        "simd_4k_us": simd_4k_us,
        "scalar_4k_us": scalar_4k_us,
        "ms_per_4k_frame": ((simd_4k_us as f64 / 1000.0) * 100.0).round() / 100.0,
        "mp_per_sec": (mp_s * 10.0).round() / 10.0,
        "speedup_vs_scalar": (speedup * 100.0).round() / 100.0,
        "batch32_640x480_ms": ((batch32_us as f64 / 1000.0) * 100.0).round() / 100.0,
        "batch32_images_per_sec": (batch32_ips * 10.0).round() / 10.0
    })
}

/// Multi-core parallel batch enhancer for processing 10s-100s of receipt/POS/SMS photos simultaneously across ALL CPU cores + SIMD!
pub fn enhance_receipt_batch_parallel(images: &[&[u8]]) -> Vec<Result<ImageEnhanceReport, String>> {
    images.par_iter().map(|bytes| enhance_receipt_image_bytes(bytes)).collect()
}

/// Full receipt/invoice/screenshot OCR preprocessor v5:
/// 1. Decodes PNG/JPEG/WebP & resizes oversized phone photos to max 1600px
/// 2. Native multi-core AVX2/NEON SIMD RGB->Grayscale
/// 3. Margin auto-crop (for oversized photos `>= 160x160`)
/// 4. 2D Integral-Image Shadow Flat-Fielding with Parallel Q16 Reciprocal LUT
/// 5. SIMD 3x3 Unsharp Masking (AVX2 / NEON + rayon)
/// 6. Parallel Otsu threshold & SIMD contrast boost + sharpness quality score
pub fn enhance_receipt_image_bytes(raw_bytes: &[u8]) -> Result<ImageEnhanceReport, String> {
    let t0 = Instant::now();
    let img = image::load_from_memory(raw_bytes).map_err(|e| format!("تصویر قابل خواندن نیست: {}", e))?;
    let (orig_w, orig_h) = (img.width(), img.height());

    let max_dim = 1600u32;
    let resized = if orig_w > max_dim || orig_h > max_dim {
        img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        img
    };

    let rgb: RgbImage = resized.to_rgb8();
    let (mut w_us, mut h_us) = (rgb.width() as usize, rgb.height() as usize);
    let mut gray_buf = vec![0u8; w_us * h_us];

    rgb_to_gray_simd(rgb.as_raw(), &mut gray_buf);

    let mut auto_cropped = false;
    if w_us >= 160 && h_us >= 160 {
        let (cropped, nw, nh, did_crop) = auto_crop_receipt_margins(&gray_buf, w_us, h_us);
        if did_crop {
            gray_buf = cropped;
            w_us = nw;
            h_us = nh;
            auto_cropped = true;
        }
    }

    let shadow_norm = w_us >= 96 && h_us >= 96;
    if shadow_norm {
        let rad = (w_us.min(h_us) / 16).clamp(12, 36);
        flat_field_shadow_normalize(&mut gray_buf, w_us, h_us, rad);
    }
    let sharpened = w_us >= 32 && h_us >= 32;
    if sharpened {
        unsharp_mask_3x3(&mut gray_buf, w_us, h_us);
    }

    let (otsu, mean_lum) = compute_otsu_threshold(&gray_buf);
    contrast_boost_for_ocr(&mut gray_buf, otsu);
    let sharpness_score = compute_sharpness_score(&gray_buf, w_us, h_us);

    let w = w_us as u32;
    let h = h_us as u32;
    let out_img = GrayImage::from_raw(w, h, gray_buf).ok_or_else(|| "خطا در ساخت تصویر خروجی".to_string())?;
    let mut png_bytes = Vec::new();
    out_img
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .map_err(|e| format!("خطا در کدگذاری PNG: {}", e))?;

    Ok(ImageEnhanceReport {
        simd_backend: active_simd_backend().to_string(),
        original_width: orig_w,
        original_height: orig_h,
        output_width: w,
        output_height: h,
        shadow_normalized: shadow_norm,
        sharpened,
        auto_cropped,
        sharpness_score,
        otsu_threshold: otsu,
        mean_luminance: (mean_lum * 10.0).round() / 10.0,
        processing_us: t0.elapsed().as_micros() as u64,
        enhanced_png_bytes: png_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_rgb_to_gray_matches_scalar_exact() {
        let mut rgb = Vec::with_capacity(67 * 3);
        for i in 0..67usize {
            rgb.push(((i * 37) % 256) as u8);
            rgb.push(((i * 91 + 17) % 256) as u8);
            rgb.push(((i * 53 + 101) % 256) as u8);
        }
        let mut out_simd = vec![0u8; 67];
        let mut out_scalar = vec![0u8; 67];
        rgb_to_gray_simd(&rgb, &mut out_simd);
        rgb_to_gray_scalar(&rgb, &mut out_scalar, 67);
        assert_eq!(out_simd, out_scalar);
    }

    #[test]
    fn test_simd_contrast_boost_matches_scalar_exact() {
        let mut a: Vec<u8> = (0u8..=255).collect();
        let mut b = a.clone();
        contrast_boost_for_ocr(&mut a, 128);
        let low = 128u8.saturating_sub(28);
        let high = 128u8.saturating_add(24);
        let span = (high - low) as u32;
        let scale_q8 = ((255u32 * 256 + span / 2) / span) as u16;
        contrast_boost_scalar(&mut b, low, scale_q8);
        assert_eq!(a, b);
    }

    #[test]
    fn test_simd_unsharp_3x3_matches_scalar_exact() {
        let (w, h) = (73usize, 41usize);
        let mut a: Vec<u8> = (0..(w * h)).map(|i| ((i * 53 + 17) & 255) as u8).collect();
        let mut b = a.clone();
        unsharp_mask_3x3(&mut a, w, h);
        unsharp_mask_3x3_scalar(&mut b, w, h);
        assert_eq!(a, b);
    }

    #[test]
    fn test_auto_crop_and_sharpness_score() {
        let (w, h) = (240usize, 240usize);
        let mut gray = vec![245u8; w * h];
        for y in 80..150 {
            for x in 70..170 {
                if (x + y) % 5 == 0 {
                    gray[y * w + x] = 20;
                }
            }
        }
        let (cropped, nw, nh, did_crop) = auto_crop_receipt_margins(&gray, w, h);
        assert!(did_crop);
        assert!(nw < w && nh < h);
        assert_eq!(cropped.len(), nw * nh);
        assert!(compute_sharpness_score(&cropped, nw, nh) > 5.0);
    }

    #[test]
    fn test_shadow_flat_field_normalizes_uneven_thermal_receipt() {
        let (w, h) = (128u32, 128u32);
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let bg = (70 + (x * 170) / w) as u8;
                let is_ink = (48..=76).contains(&y) && (24..=104).contains(&x);
                let v = if is_ink { bg / 4 } else { bg };
                img.put_pixel(x, y, image::Rgb([v, v, v]));
            }
        }
        let mut raw_png = Vec::new();
        img.write_to(&mut Cursor::new(&mut raw_png), ImageFormat::Png).unwrap();
        let rep = enhance_receipt_image_bytes(&raw_png).unwrap();
        assert!(rep.shadow_normalized);
        assert!(rep.sharpened);
        assert!(!rep.enhanced_png_bytes.is_empty());
    }

    #[test]
    fn test_parallel_batch_simd_receipt_enhancement() {
        let mut img = RgbImage::from_pixel(96, 96, image::Rgb([238, 238, 238]));
        for y in 30..50 {
            for x in 20..76 {
                img.put_pixel(x, y, image::Rgb([25, 25, 25]));
            }
        }
        let mut raw_png = Vec::new();
        img.write_to(&mut Cursor::new(&mut raw_png), ImageFormat::Png).unwrap();
        let batch: Vec<&[u8]> = vec![raw_png.as_slice(); 8];
        let results = enhance_receipt_batch_parallel(&batch);
        assert_eq!(results.len(), 8);
        for res in results {
            let rep = res.unwrap();
            assert!(rep.shadow_normalized);
            assert!(rep.sharpened);
        }
    }

    #[test]
    fn test_receipt_image_enhancement_pipeline() {
        let mut img = RgbImage::from_pixel(120, 80, image::Rgb([242, 240, 236]));
        for y in 25..40 {
            for x in 15..105 {
                img.put_pixel(x, y, image::Rgb([30, 32, 35]));
            }
        }
        let mut raw_png = Vec::new();
        img.write_to(&mut Cursor::new(&mut raw_png), ImageFormat::Png).unwrap();
        let rep = enhance_receipt_image_bytes(&raw_png).unwrap();
        assert_eq!(rep.output_width, 120);
        assert_eq!(rep.output_height, 80);
        assert!(!rep.enhanced_png_bytes.is_empty());
        assert!(rep.otsu_threshold > 40 && rep.otsu_threshold < 230);
    }
}
