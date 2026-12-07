//! int8-Matrixmultiplikation: Gewichte int8 je Ausgabespalte, Eingaben dynamisch int8 je Zeile.
//! Der Rechenkern wird beim Start gewählt:
//! - x86_64 mit AVX2: vpmaddubsw + vpmaddwd, Vorzeichen per |a| · sign(w, a) wie in ggml
//!   (Paare höchstens 2·127·127 = 32258, nie gekappt).
//! - aarch64 mit dotprod (ARMv8.2+): sdot, vier Produkte je 32-Bit-Spur in einer Instruktion.
//! - aarch64 ohne dotprod (z. B. Cortex-A53/A72): smull + smlal (zwei k-Vierer, höchstens
//!   2·2·127·127 = 64516 – passt nicht in i16!) – deshalb je k-Vierer smull, dann sadalp.
//! - sonst eine einfache Schleife.
//! Alle Wege rechnen exakt in Ganzzahlen und liefern bitgleiche Ergebnisse.
//!
//! Gewichte gepackt als [Spaltenblock je 16][k/4][16 Spalten][4 k]: je k-Vierer 64 Bytes,
//! vier Bytes der Eingabe werden auf alle Spuren verteilt.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(dead_code)]
pub enum Isa {
    Scalar,
    Avx2,
    NeonDot,
    Neon,
}

/// Bester Kern dieser CPU; NO_SIMD=1 erzwingt die Schleife, NO_DOTPROD=1 den NEON-Kern ohne sdot.
pub fn best_isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        if std::env::var_os("NO_SIMD").is_some() {
            return Isa::Scalar;
        }
        #[cfg(target_arch = "x86_64")]
        if std::env::var_os("NO_AVX2").is_none() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Isa::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::env::var_os("NO_DOTPROD").is_none() && std::arch::is_aarch64_feature_detected!("dotprod") {
                return Isa::NeonDot;
            }
            return Isa::Neon;
        }
        #[allow(unreachable_code)]
        Isa::Scalar
    })
}

/// Alle Kerne, die auf dieser CPU laufen (für den Selbsttest).
pub fn available_isas() -> Vec<Isa> {
    let mut v = vec![Isa::Scalar];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        v.push(Isa::Avx2);
    }
    #[cfg(target_arch = "aarch64")]
    {
        v.push(Isa::Neon);
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            v.push(Isa::NeonDot);
        }
    }
    v
}

pub struct QLinear {
    pub k: usize,
    kq: usize, // k/4 aufgerundet
    pub n: usize,
    blocks: usize, // n/16 aufgerundet
    gq: usize,     // k-Vierer je Eingabe-Skala (0 = eine Skala je Zeile)
    packed: Vec<i8>,
    scale: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl QLinear {
    /// wt: [k, n] float (Zeile = Eingabe), int8 je Spalte.
    pub fn new(wt: &[f32], k: usize, n: usize, bias: Option<Vec<f32>>) -> QLinear {
        QLinear::grouped(wt, k, n, bias, 0)
    }

    /// Wie `new`, aber die Eingaben bekommen eine Skala je `group` Werte (Vielfaches von 4, 0 = je Zeile).
    /// k wird dafür mit Nullen auf ein Vielfaches von `group` aufgefüllt.
    pub fn grouped(wt: &[f32], k: usize, n: usize, bias: Option<Vec<f32>>, group: usize) -> QLinear {
        assert!(group % 4 == 0);
        let gq = group / 4;
        let kq = if gq > 0 { k.div_ceil(group) * gq } else { k.div_ceil(4) };
        let blocks = n.div_ceil(16);
        let mut scale = vec![1f32; n];
        for j in 0..n {
            let m = (0..k).map(|i| wt[i * n + j].abs()).fold(0f32, f32::max);
            if m > 0.0 {
                scale[j] = m / 127.0;
            }
        }
        let mut packed = vec![0i8; blocks * kq * 64];
        for i in 0..k {
            for j in 0..n {
                let q = (wt[i * n + j] / scale[j]).round().clamp(-127.0, 127.0) as i8;
                packed[(((j / 16) * kq + i / 4) * 16 + j % 16) * 4 + i % 4] = q;
            }
        }
        QLinear { k, kq, n, blocks, gq, packed, scale, bias }
    }

    /// Die Gewichte zurückgerechnet als float [k, n] (für „Eingabe float, Gewicht int8“).
    pub fn dequantized(&self) -> Vec<f32> {
        let mut wt = vec![0f32; self.k * self.n];
        for i in 0..self.k {
            for j in 0..self.n {
                let q = self.packed[(((j / 16) * self.kq + i / 4) * 16 + j % 16) * 4 + i % 4];
                wt[i * self.n + j] = q as f32 * self.scale[j];
            }
        }
        wt
    }

    /// Skalen je Zeile (1 oder kq/gq Gruppen).
    fn groups(&self) -> usize {
        if self.gq > 0 { self.kq / self.gq } else { 1 }
    }

    /// Eingaben nach int8, Zeilenlänge 4·kq (Rest mit 0 aufgefüllt); eine Skala je Zeile und Gruppe.
    fn quantize_rows(&self, x: &[f32], rows: usize) -> (Vec<i8>, Vec<f32>) {
        let kp = self.kq * 4;
        let ng = self.groups();
        let len = if self.gq > 0 { self.gq * 4 } else { self.k };
        let mut q = vec![0i8; rows * kp];
        let mut s = vec![1f32; rows * ng];
        for r in 0..rows {
            let row = &x[r * self.k..(r + 1) * self.k];
            for g in 0..ng {
                let part = &row[(g * len).min(self.k)..((g + 1) * len).min(self.k)];
                let m = part.iter().fold(0f32, |a, v| a.max(v.abs()));
                let sc = if m > 0.0 { m / 127.0 } else { 1.0 };
                s[r * ng + g] = sc;
                let inv = 1.0 / sc;
                for (i, v) in part.iter().enumerate() {
                    q[r * kp + g * len + i] = (v * inv).round() as i8;
                }
            }
        }
        (q, s)
    }

    /// y [rows, n] = x [rows, k] · W (+ bias); `split`: Spaltenblöcke auf zwei Threads.
    pub fn apply(&self, x: &[f32], rows: usize, split: bool) -> Vec<f32> {
        self.apply_with(best_isa(), x, rows, split)
    }

    pub fn apply_with(&self, isa: Isa, x: &[f32], rows: usize, split: bool) -> Vec<f32> {
        let (q, s) = self.quantize_rows(x, rows);
        let mut y = vec![0f32; rows * self.n];
        let yp = Ptr(y.as_mut_ptr());
        if split && self.blocks >= 2 && rows * self.k * self.n >= (1 << 18) {
            let half = self.blocks / 2;
            rayon::join(|| self.blocks_range(isa, &q, &s, rows, yp, 0, half),
                        || self.blocks_range(isa, &q, &s, rows, yp, half, self.blocks));
        } else {
            self.blocks_range(isa, &q, &s, rows, yp, 0, self.blocks);
        }
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn blocks_range(&self, isa: Isa, q: &[i8], s: &[f32], rows: usize, y: Ptr, from: usize, to: usize) {
        if self.gq > 0 {
            return self.blocks_range_grouped(isa, q, s, rows, y, from, to);
        }
        let kp = self.kq * 4;
        let mut acc4 = [[0i32; 16]; 4];
        let mut acc1 = [[0i32; 16]; 1];
        for b in from..to {
            let w = &self.packed[b * self.kq * 64..(b + 1) * self.kq * 64];
            let mut r = 0;
            while r < rows {
                let a = &q[r * kp..];
                if rows - r >= 4 {
                    kernel::<4>(isa, a, kp, w, self.kq, &mut acc4);
                    self.store(&acc4, r, b, s, y);
                    r += 4;
                } else {
                    kernel::<1>(isa, a, kp, w, self.kq, &mut acc1);
                    self.store(&acc1, r, b, s, y);
                    r += 1;
                }
            }
        }
    }

    /// Mit Gruppen-Skalen: je Gruppe (gq k-Vierer) der Ganzzahl-Kern, dann float skalieren und summieren.
    #[allow(clippy::too_many_arguments)]
    fn blocks_range_grouped(&self, isa: Isa, q: &[i8], s: &[f32], rows: usize, y: Ptr, from: usize, to: usize) {
        let (kp, ng, gq) = (self.kq * 4, self.groups(), self.gq);
        for b in from..to {
            let w = &self.packed[b * self.kq * 64..(b + 1) * self.kq * 64];
            let mut r = 0;
            while r < rows {
                if rows - r >= 4 {
                    self.grouped_rows::<4>(isa, q, s, kp, ng, gq, w, r, b, y);
                    r += 4;
                } else {
                    self.grouped_rows::<1>(isa, q, s, kp, ng, gq, w, r, b, y);
                    r += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn grouped_rows<const MR: usize>(&self, isa: Isa, q: &[i8], s: &[f32], kp: usize, ng: usize, gq: usize,
                                     w: &[i8], r: usize, b: usize, y: Ptr) {
        let mut facc = [[0f32; 16]; MR];
        kernel_grouped::<MR>(isa, &q[r * kp..], kp, w, gq, ng, &s[r * ng..], &mut facc);
        for (dr, row) in facc.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                let j = b * 16 + c;
                if j >= self.n {
                    break;
                }
                let mut out = v * self.scale[j];
                if let Some(bias) = &self.bias {
                    out += bias[j];
                }
                unsafe { *y.0.add((r + dr) * self.n + j) = out };
            }
        }
    }

    fn store<const MR: usize>(&self, acc: &[[i32; 16]; MR], r: usize, b: usize, s: &[f32], y: Ptr) {
        for (dr, row) in acc.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                let j = b * 16 + c;
                if j >= self.n {
                    break;
                }
                let mut out = *v as f32 * s[r + dr] * self.scale[j];
                if let Some(bias) = &self.bias {
                    out += bias[j];
                }
                unsafe { *y.0.add((r + dr) * self.n + j) = out };
            }
        }
    }
}

/// acc[r][c] = Σ_k a[r·kp + k] · w[k, c] für einen Spaltenblock (16 Spalten).
fn kernel<const MR: usize>(isa: Isa, a: &[i8], kp: usize, w: &[i8], kq: usize, acc: &mut [[i32; 16]; MR]) {
    assert!(a.len() >= (MR - 1) * kp + kq * 4 && w.len() >= kq * 64);
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { kernel_avx2::<MR>(a.as_ptr(), kp, w.as_ptr(), kq, acc) },
        #[cfg(target_arch = "aarch64")]
        Isa::NeonDot => unsafe { kernel_neon_dot::<MR>(a.as_ptr(), kp, w.as_ptr(), kq, acc) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            // 8 Akkumulatoren je Zeile: höchstens zwei Zeilen zugleich, sonst gehen die Register aus
            for r in (0..MR).step_by(2) {
                if r + 1 < MR {
                    let mut two = [[0i32; 16]; 2];
                    unsafe { kernel_neon::<2>(a.as_ptr().add(r * kp), kp, w.as_ptr(), kq, &mut two) };
                    acc[r] = two[0];
                    acc[r + 1] = two[1];
                } else {
                    let mut one = [[0i32; 16]; 1];
                    unsafe { kernel_neon::<1>(a.as_ptr().add(r * kp), kp, w.as_ptr(), kq, &mut one) };
                    acc[r] = one[0];
                }
            }
        }
        _ => kernel_scalar::<MR>(a, kp, w, kq, acc),
    }
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

fn kernel_scalar<const MR: usize>(a: &[i8], kp: usize, w: &[i8], kq: usize, acc: &mut [[i32; 16]; MR]) {
    for (r, row) in acc.iter_mut().enumerate() {
        *row = [0; 16];
        for kk in 0..kq {
            for c in 0..16 {
                for t in 0..4 {
                    row[c] += a[r * kp + kk * 4 + t] as i32 * w[(kk * 16 + c) * 4 + t] as i32;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_avx2<const MR: usize>(a: *const i8, kp: usize, w: *const i8, kq: usize, out: &mut [[i32; 16]; MR]) {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = [_mm256_setzero_si256(); MR];
        let mut acc1 = [_mm256_setzero_si256(); MR];
        for kk in 0..kq {
            let w0 = _mm256_loadu_si256(w.add(kk * 64) as *const __m256i);
            let w1 = _mm256_loadu_si256(w.add(kk * 64 + 32) as *const __m256i);
            for r in 0..MR {
                let av = _mm256_set1_epi32((a.add(r * kp + kk * 4) as *const i32).read_unaligned());
                let aa = _mm256_abs_epi8(av);
                let p0 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w0, av));
                let p1 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w1, av));
                acc0[r] = _mm256_add_epi32(acc0[r], _mm256_madd_epi16(p0, ones));
                acc1[r] = _mm256_add_epi32(acc1[r], _mm256_madd_epi16(p1, ones));
            }
        }
        for r in 0..MR {
            _mm256_storeu_si256(out[r].as_mut_ptr() as *mut __m256i, acc0[r]);
            _mm256_storeu_si256(out[r].as_mut_ptr().add(8) as *mut __m256i, acc1[r]);
        }
    }
}

/// sdot: Spur i von vdotq_s32(acc, w, a) addiert w[4i..4i+4]·a[4i..4i+4]. Ein 16-Byte-Gewichtsvektor
/// hält 4 Spalten × 4 k, die Eingabe wird als 4-Byte-Gruppe auf alle Spuren verteilt.
/// Vier Vektoren = 16 Spalten; bei MR = 4 belegen die Akkumulatoren 16 der 32 Register.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn kernel_neon_dot<const MR: usize>(a: *const i8, kp: usize, w: *const i8, kq: usize, out: &mut [[i32; 16]; MR]) {
    // vdotq_s32 ist in Rust noch unstabil (stdarch_neon_dotprod) – daher sdot als Inline-Assembler.
    // Lane-Form: „sdot acc.4s, w.16b, a.4b[L]“ nimmt die 4-Byte-Gruppe L aus a für alle Spuren,
    // so deckt eine 16-Byte-Ladung der Eingabe vier k-Vierer ab.
    macro_rules! sdot_lane {
        ($acc:expr, $w:expr, $a:expr, $lane:literal) => {
            core::arch::asm!(concat!("sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[", $lane, "]"),
                acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg) $a,
                options(pure, nomem, nostack, preserves_flags))
        };
    }
    macro_rules! step {
        ($acc:ident, $wp:expr, $av:expr, $lane:literal) => {{
            let wp = $wp;
            let (w0, w1, w2, w3) = (vld1q_s8(wp), vld1q_s8(wp.add(16)), vld1q_s8(wp.add(32)), vld1q_s8(wp.add(48)));
            for r in 0..MR {
                sdot_lane!($acc[r][0], w0, $av[r], $lane);
                sdot_lane!($acc[r][1], w1, $av[r], $lane);
                sdot_lane!($acc[r][2], w2, $av[r], $lane);
                sdot_lane!($acc[r][3], w3, $av[r], $lane);
            }
        }};
    }
    unsafe {
        let mut acc = [[vdupq_n_s32(0); 4]; MR];
        let mut kk = 0;
        while kk + 4 <= kq {
            let mut av = [vdupq_n_s8(0); MR];
            for r in 0..MR {
                av[r] = vld1q_s8(a.add(r * kp + kk * 4));
            }
            step!(acc, w.add(kk * 64), av, "0");
            step!(acc, w.add(kk * 64 + 64), av, "1");
            step!(acc, w.add(kk * 64 + 128), av, "2");
            step!(acc, w.add(kk * 64 + 192), av, "3");
            kk += 4;
        }
        while kk < kq {
            let mut av = [vdupq_n_s8(0); MR];
            for r in 0..MR {
                av[r] = vreinterpretq_s8_s32(vdupq_n_s32((a.add(r * kp + kk * 4) as *const i32).read_unaligned()));
            }
            step!(acc, w.add(kk * 64), av, "0");
            kk += 1;
        }
        for r in 0..MR {
            for v in 0..4 {
                vst1q_s32(out[r].as_mut_ptr().add(4 * v), acc[r][v]);
            }
        }
    }
}

/// Ohne sdot: smull (8 × i8·i8 → i16) für je zwei Spalten × 4 k, dann sadalp (Paare → i32 addieren).
/// Akkumulator j hält [c2j: k0+k1, c2j: k2+k3, c2j+1: k0+k1, c2j+1: k2+k3]; am Ende addp.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn kernel_neon<const MR: usize>(a: *const i8, kp: usize, w: *const i8, kq: usize, out: &mut [[i32; 16]; MR]) {
    unsafe {
        let mut acc = [[vdupq_n_s32(0); 8]; MR];
        for kk in 0..kq {
            let wp = w.add(kk * 64);
            let wv = [vld1q_s8(wp), vld1q_s8(wp.add(16)), vld1q_s8(wp.add(32)), vld1q_s8(wp.add(48))];
            for r in 0..MR {
                let av = vreinterpretq_s8_s32(vdupq_n_s32((a.add(r * kp + kk * 4) as *const i32).read_unaligned()));
                let al = vget_low_s8(av);
                for v in 0..4 {
                    acc[r][2 * v] = vpadalq_s16(acc[r][2 * v], vmull_s8(vget_low_s8(wv[v]), al));
                    acc[r][2 * v + 1] = vpadalq_s16(acc[r][2 * v + 1], vmull_high_s8(wv[v], av));
                }
            }
        }
        for r in 0..MR {
            for v in 0..4 {
                vst1q_s32(out[r].as_mut_ptr().add(4 * v), vpaddq_s32(acc[r][2 * v], acc[r][2 * v + 1]));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Gruppen-Kerne: je Gruppe (gq k-Vierer) in Ganzzahlen zählen, dann in den Registern nach float
// wandeln und mit der Skala der Zeile per fma aufaddieren: f = fma(float(summe), skala, f).
// Gleiche Reihenfolge und fma überall – dadurch bitgleich mit der Schleife.
// ---------------------------------------------------------------------------------------------

/// out[r][c] = Σ_g s[r·ng + g] · Σ_{k in g} a[r·kp + k] · w[k, c] für einen Spaltenblock.
#[allow(clippy::too_many_arguments)]
fn kernel_grouped<const MR: usize>(isa: Isa, a: &[i8], kp: usize, w: &[i8], gq: usize, ng: usize, s: &[f32],
                                   out: &mut [[f32; 16]; MR]) {
    let kq = gq * ng;
    assert!(a.len() >= (MR - 1) * kp + kq * 4 && w.len() >= kq * 64 && s.len() >= (MR - 1) * ng + ng);
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { kernel_avx2_grouped::<MR>(a.as_ptr(), kp, w.as_ptr(), gq, ng, s.as_ptr(), out) },
        #[cfg(target_arch = "aarch64")]
        Isa::NeonDot if gq % 4 == 0 => unsafe {
            kernel_neon_dot_grouped::<MR>(a.as_ptr(), kp, w.as_ptr(), gq, ng, s.as_ptr(), out)
        },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon | Isa::NeonDot => {
            // 8 Ganzzahl- und 4 float-Akkumulatoren je Zeile: höchstens zwei Zeilen zugleich
            for r in (0..MR).step_by(2) {
                if r + 1 < MR {
                    let mut two = [[0f32; 16]; 2];
                    unsafe { kernel_neon_grouped::<2>(a.as_ptr().add(r * kp), kp, w.as_ptr(), gq, ng, s.as_ptr().add(r * ng), &mut two) };
                    out[r] = two[0];
                    out[r + 1] = two[1];
                } else {
                    let mut one = [[0f32; 16]; 1];
                    unsafe { kernel_neon_grouped::<1>(a.as_ptr().add(r * kp), kp, w.as_ptr(), gq, ng, s.as_ptr().add(r * ng), &mut one) };
                    out[r] = one[0];
                }
            }
        }
        _ => kernel_scalar_grouped::<MR>(a, kp, w, gq, ng, s, out),
    }
}

fn kernel_scalar_grouped<const MR: usize>(a: &[i8], kp: usize, w: &[i8], gq: usize, ng: usize, s: &[f32],
                                          out: &mut [[f32; 16]; MR]) {
    for (r, row) in out.iter_mut().enumerate() {
        *row = [0.0; 16];
        for g in 0..ng {
            let sc = s[r * ng + g];
            for c in 0..16 {
                let mut sum = 0i32;
                for kk in g * gq..(g + 1) * gq {
                    for t in 0..4 {
                        sum += a[r * kp + kk * 4 + t] as i32 * w[(kk * 16 + c) * 4 + t] as i32;
                    }
                }
                row[c] = (sum as f32).mul_add(sc, row[c]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2_grouped<const MR: usize>(a: *const i8, kp: usize, w: *const i8, gq: usize, ng: usize,
                                               s: *const f32, out: &mut [[f32; 16]; MR]) {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f0 = [_mm256_setzero_ps(); MR];
        let mut f1 = [_mm256_setzero_ps(); MR];
        for g in 0..ng {
            let mut acc0 = [_mm256_setzero_si256(); MR];
            let mut acc1 = [_mm256_setzero_si256(); MR];
            for kk in g * gq..(g + 1) * gq {
                let w0 = _mm256_loadu_si256(w.add(kk * 64) as *const __m256i);
                let w1 = _mm256_loadu_si256(w.add(kk * 64 + 32) as *const __m256i);
                for r in 0..MR {
                    let av = _mm256_set1_epi32((a.add(r * kp + kk * 4) as *const i32).read_unaligned());
                    let aa = _mm256_abs_epi8(av);
                    let p0 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w0, av));
                    let p1 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w1, av));
                    acc0[r] = _mm256_add_epi32(acc0[r], _mm256_madd_epi16(p0, ones));
                    acc1[r] = _mm256_add_epi32(acc1[r], _mm256_madd_epi16(p1, ones));
                }
            }
            for r in 0..MR {
                let sc = _mm256_set1_ps(*s.add(r * ng + g));
                f0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0[r]), sc, f0[r]);
                f1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1[r]), sc, f1[r]);
            }
        }
        for r in 0..MR {
            _mm256_storeu_ps(out[r].as_mut_ptr(), f0[r]);
            _mm256_storeu_ps(out[r].as_mut_ptr().add(8), f1[r]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn kernel_neon_dot_grouped<const MR: usize>(a: *const i8, kp: usize, w: *const i8, gq: usize, ng: usize,
                                                   s: *const f32, out: &mut [[f32; 16]; MR]) {
    macro_rules! sdot_lane {
        ($acc:expr, $w:expr, $a:expr, $lane:literal) => {
            core::arch::asm!(concat!("sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[", $lane, "]"),
                acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg) $a,
                options(pure, nomem, nostack, preserves_flags))
        };
    }
    macro_rules! step {
        ($acc:ident, $wp:expr, $av:expr, $lane:literal) => {{
            let wp = $wp;
            let (w0, w1, w2, w3) = (vld1q_s8(wp), vld1q_s8(wp.add(16)), vld1q_s8(wp.add(32)), vld1q_s8(wp.add(48)));
            for r in 0..MR {
                sdot_lane!($acc[r][0], w0, $av[r], $lane);
                sdot_lane!($acc[r][1], w1, $av[r], $lane);
                sdot_lane!($acc[r][2], w2, $av[r], $lane);
                sdot_lane!($acc[r][3], w3, $av[r], $lane);
            }
        }};
    }
    unsafe {
        let mut f = [[vdupq_n_f32(0.0); 4]; MR];
        for g in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 4]; MR];
            let mut kk = g * gq;
            while kk < (g + 1) * gq {
                let mut av = [vdupq_n_s8(0); MR];
                for r in 0..MR {
                    av[r] = vld1q_s8(a.add(r * kp + kk * 4));
                }
                step!(acc, w.add(kk * 64), av, "0");
                step!(acc, w.add(kk * 64 + 64), av, "1");
                step!(acc, w.add(kk * 64 + 128), av, "2");
                step!(acc, w.add(kk * 64 + 192), av, "3");
                kk += 4;
            }
            for r in 0..MR {
                let sc = vdupq_n_f32(*s.add(r * ng + g));
                for v in 0..4 {
                    f[r][v] = vfmaq_f32(f[r][v], vcvtq_f32_s32(acc[r][v]), sc);
                }
            }
        }
        for r in 0..MR {
            for v in 0..4 {
                vst1q_f32(out[r].as_mut_ptr().add(4 * v), f[r][v]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn kernel_neon_grouped<const MR: usize>(a: *const i8, kp: usize, w: *const i8, gq: usize, ng: usize,
                                               s: *const f32, out: &mut [[f32; 16]; MR]) {
    unsafe {
        let mut f = [[vdupq_n_f32(0.0); 4]; MR];
        for g in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 8]; MR];
            for kk in g * gq..(g + 1) * gq {
                let wp = w.add(kk * 64);
                let wv = [vld1q_s8(wp), vld1q_s8(wp.add(16)), vld1q_s8(wp.add(32)), vld1q_s8(wp.add(48))];
                for r in 0..MR {
                    let av = vreinterpretq_s8_s32(vdupq_n_s32((a.add(r * kp + kk * 4) as *const i32).read_unaligned()));
                    let al = vget_low_s8(av);
                    for v in 0..4 {
                        acc[r][2 * v] = vpadalq_s16(acc[r][2 * v], vmull_s8(vget_low_s8(wv[v]), al));
                        acc[r][2 * v + 1] = vpadalq_s16(acc[r][2 * v + 1], vmull_high_s8(wv[v], av));
                    }
                }
            }
            for r in 0..MR {
                let sc = vdupq_n_f32(*s.add(r * ng + g));
                for v in 0..4 {
                    let sum = vpaddq_s32(acc[r][2 * v], acc[r][2 * v + 1]);
                    f[r][v] = vfmaq_f32(f[r][v], vcvtq_f32_s32(sum), sc);
                }
            }
        }
        for r in 0..MR {
            for v in 0..4 {
                vst1q_f32(out[r].as_mut_ptr().add(4 * v), f[r][v]);
            }
        }
    }
}

/// Jeder verfügbare Kern muss bitgleich mit der Schleife rechnen – auch bei krummen Größen.
pub fn selftest() {
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let isas = available_isas();
    println!("Kerne auf dieser CPU: {isas:?}, gewählt: {:?}", best_isa());
    let mut cases = 0;
    for &(k, n) in &[(1, 1), (3, 5), (4, 16), (7, 17), (64, 64), (96, 257), (130, 33), (256, 1024), (1023, 31)] {
        for rows in [1, 2, 3, 4, 5, 7, 8, 64] {
            let wt: Vec<f32> = (0..k * n).map(|_| rnd() as f32).collect();
            // Ausreißer erzwingen ±127 in Gewichten und Eingaben
            let mut x: Vec<f32> = (0..rows * k).map(|_| rnd() as f32 * 3.0).collect();
            x[0] = -50.0;
            for group in [0, 32, 64, 128] {
                let lin = QLinear::grouped(&wt, k, n, None, group);
                let reference = lin.apply_with(Isa::Scalar, &x, rows, false);
                for &isa in &isas[1..] {
                    for split in [false, true] {
                        let y = lin.apply_with(isa, &x, rows, split);
                        if y != reference {
                            let bad = y.iter().zip(&reference).filter(|(a, b)| a != b).count();
                            panic!("{isa:?} weicht ab: k={k} n={n} rows={rows} group={group} split={split}: {bad} Werte");
                        }
                    }
                }
                // Gruppen: nahe an float (Fehler höchstens im Bereich der int8-Rundung)
                if group > 0 {
                    let deq = lin.dequantized();
                    for rr in 0..rows {
                        for j in 0..n {
                            let exact: f32 = (0..k).map(|i| x[rr * k + i] * deq[i * n + j]).sum();
                            // je Eingabe höchstens eine halbe Rundungsstufe ihrer Gruppe daneben
                            let step = |i: usize| {
                                let g0 = i / group * group;
                                (g0..(g0 + group).min(k)).map(|t| x[rr * k + t].abs()).fold(0f32, f32::max) / 127.0
                            };
                            let bound: f32 = (0..k).map(|i| step(i) * 0.5 * deq[i * n + j].abs()).sum::<f32>() * 1.001 + 1e-4;
                            assert!((reference[rr * n + j] - exact).abs() <= bound,
                                    "Gruppen-Ergebnis zu weit weg: k={k} n={n} {} vs {exact}", reference[rr * n + j]);
                        }
                    }
                }
                cases += 1;
            }
        }
    }
    println!("Selbsttest bestanden: {cases} Größen, alle Kerne bitgleich mit der Schleife");
}
