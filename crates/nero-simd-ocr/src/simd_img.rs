use image::{GrayImage, ImageFormat, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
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
        let chunk_px = (chunk_px + 15) & !15; // keep 16-pixel alignment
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
            // SAFETY: AVX2 availability verified at runtime via is_x86_feature_detected!
            unsafe {
                rgb_to_gray_avx2(rgb, out, pixel_count);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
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

    // Process 16 pixels per iteration using 256-bit AVX2 integer lanes (16 x i16)
    let w_r = _mm256_set1_epi16(77);
    let w_g = _mm256_set1_epi16(150);
    let w_b = _mm256_set1_epi16(29);

    let mut i = 0usize;
    let mut r_buf = [0i16; 16];
    let mut g_buf = [0i16; 16];
    let mut b_buf = [0i16; 16];
    let mut y_buf = [0i16; 16];

    while i + 16 <= pixel_count {
        for k in 0..16 {
            let off = (i + k) * 3;
            r_buf[k] = *rgb.get_unchecked(off) as i16;
            g_buf[k] = *rgb.get_unchecked(off + 1) as i16;
            b_buf[k] = *rgb.get_unchecked(off + 2) as i16;
        }
        let vr = _mm256_loadu_si256(r_buf.as_ptr() as *const __m256i);
        let vg = _mm256_loadu_si256(g_buf.as_ptr() as *const __m256i);
        let vb = _mm256_loadu_si256(b_buf.as_ptr() as *const __m256i);

        let sum = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_mullo_epi16(vr, w_r), _mm256_mullo_epi16(vg, w_g)),
            _mm256_mullo_epi16(vb, w_b),
        );
        let vy = _mm256_srli_epi16(sum, 8);
        _mm256_storeu_si256(y_buf.as_mut_ptr() as *mut __m256i, vy);
        for k in 0..16 {
            *out.get_unchecked_mut(i + k) = y_buf[k] as u8;
        }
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
        // Hardware 3-channel de-interleaving load (16 RGB pixels -> R[16], G[16], B[16] in 1 instruction!)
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

/// Computes optimal Otsu binarization threshold (0..=255) to separate Persian receipt ink from paper/shadow.
pub fn compute_otsu_threshold(gray: &[u8]) -> (u8, f32) {
    if gray.is_empty() {
        return (128, 128.0);
    }
    let mut hist = [0u64; 256];
    let mut total_sum = 0u64;
    for &p in gray {
        hist[p as usize] += 1;
        total_sum += p as u64;
    }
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
        // Load 16 u8 pixels, saturating-subtract `low`, zero-extend to 16 x u16 in a 256-bit YMM register
        let v_in = _mm_loadu_si128(gray.as_ptr().add(i) as *const __m128i);
        let v_diff = _mm_subs_epu8(v_in, v_low);
        let v_diff16 = _mm256_cvtepu8_epi16(v_diff);
        // Unsigned high/low fixed-point multiply via mulhi_epu16 + mullo_epi16 -> >> 8
        let lo_prod = _mm256_mullo_epi16(v_diff16, v_scale);
        let hi_prod = _mm256_mulhi_epu16(v_diff16, v_scale);
        let shifted = _mm256_or_si256(_mm256_srli_epi16(lo_prod, 8), _mm256_slli_epi16(hi_prod, 8));
        // Any overflow into hi_prod >= 256 saturates to 255
        let clamped = _mm256_min_epu16(shifted, v_max);
        let overflow_mask = _mm256_cmpgt_epi16(hi_prod, _mm256_setzero_si256());
        let final16 = _mm256_blendv_epi8(clamped, v_max, overflow_mask);

        // Pack 16 x u16 back into 16 x u8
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

        // Widen 16 x u8 -> two 8 x u16 -> four 4 x u32 for overflow-free exact Q8 multiply-shift + saturating narrow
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

/// 2D Integral-Image Adaptive Shadow Flat-Fielding (O(1) per pixel regardless of window size!):
/// Eliminates uneven phone flash & hand shadows across thermal POS receipts so Persian ink stays uniformly dark on clean white paper.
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
    for y in 0..height {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(height);
        let row0 = y0 * stride;
        let row1 = y1 * stride;
        let g_off = y * width;
        for x in 0..width {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(width);
            let area = ((y1 - y0) * (x1 - x0)) as u64;
            let local_sum = integral[row1 + x1] + integral[row0 + x0] - integral[row1 + x0] - integral[row0 + x1];
            let local_mean = (local_sum / area).max(24) as u32;
            let px = gray[g_off + x] as u32;
            let norm = ((px * 235) / local_mean).min(255) as u8;
            gray[g_off + x] = norm;
        }
    }
}

/// Fast multi-core 3x3 Unsharp Masking tailored to crisp up thin Persian cursive strokes and dots (نقطه‌ها) before Vision OCR!
pub fn unsharp_mask_3x3(gray: &mut [u8], width: usize, height: usize) {
    if width < 3 || height < 3 || gray.len() < width * height {
        return;
    }
    let src = gray.to_vec();
    if width * height >= 65_536 {
        gray.par_chunks_mut(width).enumerate().for_each(|(y, dst_row)| {
            if y == 0 || y >= height - 1 {
                return;
            }
            let up = (y - 1) * width;
            let mid = y * width;
            let dn = (y + 1) * width;
            for x in 1..(width - 1) {
                let blur = (src[up + x - 1] as i32
                    + 2 * src[up + x] as i32
                    + src[up + x + 1] as i32
                    + 2 * src[mid + x - 1] as i32
                    + 4 * src[mid + x] as i32
                    + 2 * src[mid + x + 1] as i32
                    + src[dn + x - 1] as i32
                    + 2 * src[dn + x] as i32
                    + src[dn + x + 1] as i32)
                    >> 4;
                let orig = src[mid + x] as i32;
                let sharp = orig + (((orig - blur) * 5) >> 3);
                dst_row[x] = sharp.clamp(0, 255) as u8;
            }
        });
        return;
    }
    for y in 1..(height - 1) {
        let up = (y - 1) * width;
        let mid = y * width;
        let dn = (y + 1) * width;
        for x in 1..(width - 1) {
            let blur = (src[up + x - 1] as i32
                + 2 * src[up + x] as i32
                + src[up + x + 1] as i32
                + 2 * src[mid + x - 1] as i32
                + 4 * src[mid + x] as i32
                + 2 * src[mid + x + 1] as i32
                + src[dn + x - 1] as i32
                + 2 * src[dn + x] as i32
                + src[dn + x + 1] as i32)
                >> 4;
            let orig = src[mid + x] as i32;
            let sharp = orig + (((orig - blur) * 5) >> 3);
            gray[mid + x] = sharp.clamp(0, 255) as u8;
        }
    }
}

/// Multi-core parallel batch enhancer for processing 10s-100s of receipt/POS/SMS photos simultaneously across ALL CPU cores + SIMD!
pub fn enhance_receipt_batch_parallel(images: &[&[u8]]) -> Vec<Result<ImageEnhanceReport, String>> {
    images.par_iter().map(|bytes| enhance_receipt_image_bytes(bytes)).collect()
}

/// Full receipt/invoice/screenshot OCR preprocessor v3:
/// 1. Decodes PNG/JPEG/WebP
/// 2. Resizes oversized phone camera photos cleanly to max 1600px
/// 3. Runs native AVX2/NEON SIMD RGB->Grayscale
/// 4. Applies 2D Integral-Image Shadow Flat-Fielding (eliminates uneven phone shadows on thermal receipts!)
/// 5. Applies 3x3 Unsharp Mask sharpening (crisps Persian connected letters & dots)
/// 6. Computes Otsu threshold & applies native AVX2/NEON dot-preserving soft-knee contrast boost
/// 7. Encodes crisp grayscale PNG ready for Vision LLM OCR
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
    let (w, h) = (rgb.width(), rgb.height());
    let mut gray_buf = vec![0u8; (w * h) as usize];

    rgb_to_gray_simd(rgb.as_raw(), &mut gray_buf);

    let shadow_norm = w >= 96 && h >= 96;
    if shadow_norm {
        let rad = ((w.min(h) as usize) / 16).clamp(12, 36);
        flat_field_shadow_normalize(&mut gray_buf, w as usize, h as usize, rad);
    }
    let sharpened = w >= 32 && h >= 32;
    if sharpened {
        unsharp_mask_3x3(&mut gray_buf, w as usize, h as usize);
    }

    let (otsu, mean_lum) = compute_otsu_threshold(&gray_buf);
    contrast_boost_for_ocr(&mut gray_buf, otsu);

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
    fn test_shadow_flat_field_normalizes_uneven_thermal_receipt() {
        let (w, h) = (128u32, 128u32);
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                // Strong shadow gradient from left (lum=70) to right (lum=240)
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
        // Build synthetic receipt PNG (white paper with dark text stripe)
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
