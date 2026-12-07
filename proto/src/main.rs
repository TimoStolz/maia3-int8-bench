//! Wegwerf-Prototyp: Maia-3-Vorwärtsdurchlauf in Rust mit `gemm`, nach schach/maia_net.py.
//! proto <dir> <key> <modus>
//!   modus: "1" ein Thread · "gemm2" gemm teilt jede Multiplikation auf 2 Threads ·
//!          "own2" eigene Aufteilung (Spaltenhälften, Kopfgruppen, GAB ∥ QKV) auf 2 Threads
//! Elementweise Schleifen haben eine AVX2/FMA-Fassung, die beim Start gewählt wird (multiversion).

mod int8;

use gemm::Parallelism;
use multiversion::multiversion;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Single,
    Gemm2,
    Own2,
}
static MODE: OnceLock<Mode> = OnceLock::new();
fn mode() -> Mode {
    *MODE.get().unwrap()
}
fn gemm_par() -> Parallelism {
    if mode() == Mode::Gemm2 { Parallelism::Rayon(2) } else { Parallelism::None }
}
/// Ab dieser Rechenmenge (Multiplikationen) lohnt die eigene Aufteilung.
const SPLIT_WORK: usize = 1 << 18;

/// Roher Zeiger, der zwischen den beiden Hälften geteilt wird (sie schreiben getrennte Bereiche).
#[derive(Clone, Copy)]
struct P(*mut f32);
unsafe impl Send for P {}
unsafe impl Sync for P {}

/// dst[m×n] (Zeilenabstand dst_rs) = beta · lhs[m×k] · rhs[k×n] (+ dst, wenn read_dst)
#[allow(clippy::too_many_arguments)]
unsafe fn mm(
    m: usize, n: usize, k: usize,
    dst: *mut f32, dst_rs: isize, read_dst: bool,
    lhs: *const f32, lhs_cs: isize, lhs_rs: isize,
    rhs: *const f32, rhs_cs: isize, rhs_rs: isize,
    beta: f32,
) {
    unsafe {
        gemm::gemm(m, n, k, dst, 1, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                   1.0, beta, false, false, false, gemm_par());
    }
}

/// Wie `mm`, bei eigener Aufteilung nach Spalten von dst in zwei Hälften auf zwei Threads.
#[allow(clippy::too_many_arguments)]
unsafe fn mm_split(
    m: usize, n: usize, k: usize,
    dst: *mut f32, dst_rs: isize,
    lhs: *const f32, lhs_cs: isize, lhs_rs: isize,
    rhs: *const f32, rhs_cs: isize, rhs_rs: isize,
    beta: f32,
) {
    if mode() != Mode::Own2 || m * n * k < SPLIT_WORK || n < 32 {
        unsafe { mm(m, n, k, dst, dst_rs, false, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs, beta) };
        return;
    }
    let half = (n / 2 + 7) & !7;
    let (d, l, r) = (P(dst), P(lhs as *mut f32), P(rhs as *mut f32));
    rayon::join(
        || { let (d, l, r) = (d, l, r); unsafe { mm(m, half, k, d.0, dst_rs, false, l.0, lhs_cs, lhs_rs, r.0, rhs_cs, rhs_rs, beta) } },
        || {
            let (d, l, r) = (d, l, r);
            unsafe {
                mm(m, n - half, k, d.0.add(half), dst_rs, false, l.0, lhs_cs, lhs_rs,
                   r.0.offset(half as isize * rhs_cs), rhs_cs, rhs_rs, beta)
            }
        },
    );
}

struct Weights {
    data: Vec<f32>,
    tensors: HashMap<String, (usize, Vec<usize>)>,
}

impl Weights {
    fn load(path: &str) -> (Weights, usize) {
        let raw = std::fs::read(path).unwrap();
        let len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&raw[8..8 + len]).unwrap();
        let heads = header["heads"].as_u64().unwrap() as usize;
        let mut tensors = HashMap::new();
        for (name, v) in header["tensors"].as_object().unwrap() {
            let offset = v[0].as_u64().unwrap() as usize;
            let shape = v[1].as_array().unwrap().iter().map(|s| s.as_u64().unwrap() as usize).collect();
            tensors.insert(name.replace("smolgen", "gab"), (offset, shape));
        }
        let data = raw[8 + len..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        (Weights { data, tensors }, heads)
    }
    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    fn get(&self, name: &str) -> (&[f32], &[usize]) {
        let (offset, shape) = self.tensors.get(name).unwrap_or_else(|| panic!("fehlt: {name}"));
        let count: usize = shape.iter().product();
        (&self.data[*offset..offset + count], shape)
    }
    fn vec(&self, name: &str) -> Vec<f32> {
        self.get(name).0.to_vec()
    }
}

/// Lineare Schicht; Gewicht beim Laden nach [in, out] umsortiert (Zeilen von rhs zusammenhängend).
struct Linear {
    wt: Vec<f32>,
    inp: usize,
    out: usize,
    bias: Option<Vec<f32>>,
    q: Option<int8::QLinear>,
}

impl Linear {
    /// w: [out, in] wie in PyTorch, davon die Spalten [from, to).
    fn from_torch(w: &[f32], out: usize, inp: usize, from: usize, to: usize, bias: Option<Vec<f32>>) -> Linear {
        let k = to - from;
        let mut wt = vec![0f32; k * out];
        for o in 0..out {
            for i in 0..k {
                wt[i * out + o] = w[o * inp + from + i];
            }
        }
        Linear { wt, inp: k, out, bias, q: None }
    }
    fn new(w: &Weights, name: &str, bias: bool) -> Linear {
        let (data, shape) = w.get(&format!("{name}.weight"));
        let b = if bias { Some(w.vec(&format!("{name}.bias"))) } else { None };
        Linear::from_torch(data, shape[0], shape[1], 0, shape[1], b)
    }
    fn raw(w: &Weights, name: &str) -> Linear {
        let (data, shape) = w.get(name);
        Linear::from_torch(data, shape[0], shape[1], 0, shape[1], None)
    }
    /// int8 für Gewichte und Eingaben.
    fn quantize(&mut self) {
        self.q = Some(int8::QLinear::new(&self.wt, self.inp, self.out, self.bias.clone()));
    }
    /// int8, Eingaben mit einer Skala je Block von `group` Werten.
    fn quantize_grouped(&mut self, group: usize) {
        self.q = Some(int8::QLinear::grouped(&self.wt, self.inp, self.out, self.bias.clone(), group));
    }
    /// Nur die Gewichte int8 (zurückgerechnet), Eingaben float.
    fn quantize_weights(&mut self) {
        self.wt = int8::QLinear::new(&self.wt, self.inp, self.out, None).dequantized();
    }
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        if let Some(q) = &self.q {
            return q.apply(x, rows, mode() == Mode::Own2);
        }
        let mut y = vec![0f32; rows * self.out];
        unsafe {
            mm_split(rows, self.out, self.inp, y.as_mut_ptr(), self.out as isize,
                     x.as_ptr(), 1, self.inp as isize, self.wt.as_ptr(), 1, self.out as isize, 1.0);
        }
        if let Some(b) = &self.bias {
            add_rows(&mut y, b);
        }
        y
    }
}

// --- elementweise, je mit AVX2/FMA-Fassung --------------------------------------------------

#[multiversion(targets("x86_64+avx2+fma"))]
fn add_rows(y: &mut [f32], b: &[f32]) {
    for row in y.chunks_exact_mut(b.len()) {
        for (v, bb) in row.iter_mut().zip(b) {
            *v += bb;
        }
    }
}

#[multiversion(targets("x86_64+avx2+fma"))]
fn add(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// exp ohne Verzweigung (Cody-Waite + Polynom, rel. Fehler ~2e-7), vektorisierbar.
#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * std::f32::consts::LOG2_E).round();
    let r = x - k * 0.693_145_75 - k * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_3 + r * (0.008_333_45 + r * 0.001_398_2)))));
    p * f32::from_bits(((k as i32 + 127) << 23) as u32)
}

/// GELU mit erf nach Abramowitz & Stegun 7.1.26 wie in maia_net.py.
#[multiversion(targets("x86_64+avx2+fma"))]
fn gelu(x: &mut [f32]) {
    for v in x.iter_mut() {
        let z = *v * std::f32::consts::FRAC_1_SQRT_2;
        let a = z.abs();
        let t = 1.0 / (1.0 + 0.327_591_1 * a);
        let y = 1.0 - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_8) * t - 0.284_496_74) * t + 0.254_829_6)
            * t * fast_exp(-a * a);
        *v = 0.5 * *v * (1.0 + y.copysign(z));
    }
}

#[multiversion(targets("x86_64+avx2+fma"))]
fn softmax_rows(x: &mut [f32]) {
    for row in x.chunks_exact_mut(64) {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = fast_exp(*v - max);
            sum += *v;
        }
        let inv = 1.0 / sum;
        row.iter_mut().for_each(|v| *v *= inv);
    }
}

#[multiversion(targets("x86_64+avx2+fma"))]
fn layer_norm(x: &mut [f32], width: usize, w: &[f32], b: &[f32]) {
    for row in x.chunks_exact_mut(width) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((v, ww), bb) in row.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * inv * ww + bb;
        }
    }
}

#[multiversion(targets("x86_64+avx2+fma"))]
fn rms_norm(x: &mut [f32], width: usize, w: &[f32]) {
    for row in x.chunks_exact_mut(width) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let inv = 1.0 / (ms + f32::EPSILON).sqrt();
        for (v, ww) in row.iter_mut().zip(w) {
            *v *= inv * ww;
        }
    }
}

fn mean_rows(x: &[f32], width: usize) -> Vec<f32> {
    let mut m = vec![0f32; width];
    for row in x.chunks_exact(width) {
        add(&mut m, row);
    }
    let n = (x.len() / width) as f32;
    m.iter_mut().for_each(|v| *v /= n);
    m
}

// --- Netz ----------------------------------------------------------------------------------

struct Layer {
    qkv: Linear,
    out: Linear,
    sm1: Option<Linear>,
    sm2: Linear,
    ln1: (Vec<f32>, Vec<f32>),
    sm3: Linear,
    ln2: (Vec<f32>, Vec<f32>),
    ff1: Linear,
    ff2: Linear,
    norm1: Vec<f32>,
    norm2: Vec<f32>,
}

struct Net {
    heads: usize,
    width: usize,
    planes: usize,
    low: Vec<f32>,
    high: Vec<f32>,
    proj_board: Linear,
    proj_self: Linear,
    proj_oppo: Linear,
    proj_bias: Vec<f32>,
    gab: Linear, // [gen, 64·64]
    layers: Vec<Layer>,
    norm: (Vec<f32>, Vec<f32>),
    last_ln: (Vec<f32>, Vec<f32>),
    value_hidden: Linear,
    value_out: Linear,
    sq_from: Linear,
    sq_to: Linear,
    promo: Linear,
}

impl Net {
    fn new(w: &Weights, heads: usize) -> Net {
        let low = w.vec("elo_embedding_low.weight");
        let high = w.vec("elo_embedding_high.weight");
        let e = low.len();
        let (proj, pshape) = w.get("token_projection.weight");
        let (out, inp) = (pshape[0], pshape[1]);
        let planes = inp - 2 * e;
        let mut layers = Vec::new();
        let mut i = 0;
        while w.has(&format!("transformer.layers.{i}.linear1.weight")) {
            let p = format!("transformer.layers.{i}.");
            let a = format!("{p}self_attn.");
            let pair = |n: &str| (w.vec(&format!("{a}{n}.weight")), w.vec(&format!("{a}{n}.bias")));
            layers.push(Layer {
                qkv: Linear::raw(w, &format!("{a}mha.in_proj_weight")),
                out: Linear::raw(w, &format!("{a}mha.out_proj.weight")),
                sm1: w.has(&format!("{a}sm1.weight")).then(|| Linear::new(w, &format!("{a}sm1"), true)),
                sm2: Linear::new(w, &format!("{a}sm2"), true),
                ln1: pair("ln1"),
                sm3: Linear::new(w, &format!("{a}sm3"), true),
                ln2: pair("ln2"),
                ff1: Linear::new(w, &format!("{p}linear1"), true),
                ff2: Linear::new(w, &format!("{p}linear2"), true),
                norm1: w.vec(&format!("{p}norm1.weight")),
                norm2: w.vec(&format!("{p}norm2.weight")),
            });
            i += 1;
        }
        let pair = |n: &str| (w.vec(&format!("{n}.weight")), w.vec(&format!("{n}.bias")));
        Net {
            heads,
            width: out,
            planes,
            low,
            high,
            proj_board: Linear::from_torch(proj, out, inp, 0, planes, None),
            proj_self: Linear::from_torch(proj, out, inp, planes, planes + e, None),
            proj_oppo: Linear::from_torch(proj, out, inp, planes + e, planes + 2 * e, None),
            proj_bias: w.vec("token_projection.bias"),
            gab: Linear::raw(w, "gab_shared_weight"),
            layers,
            norm: pair("transformer.norm"),
            last_ln: pair("last_ln"),
            value_hidden: Linear::new(w, "fc_value_hid", true),
            value_out: Linear::new(w, "fc_value", true),
            sq_from: Linear::new(w, "proj_sq_from", false),
            sq_to: Linear::new(w, "proj_sq_to", false),
            promo: Linear::new(w, "promo_bias_proj", false),
        }
    }

    fn elo(&self, elo: f32) -> Vec<f32> {
        let f = elo.clamp(0.0, 5000.0) / 5000.0;
        self.low.iter().zip(&self.high).map(|(l, h)| f * l + (1.0 - f) * h).collect()
    }

    /// Bias je Kopf und Feldpaar aus der ganzen Stellung → [heads, 64·64]
    fn square_bias(&self, x: &[f32], layer: &Layer) -> Vec<f32> {
        let y = match &layer.sm1 {
            None => mean_rows(x, self.width),
            Some(sm1) => sm1.apply(x, 64),
        };
        let mut z = layer.sm2.apply(&y, 1);
        gelu(&mut z);
        layer_norm(&mut z, layer.sm2.out, &layer.ln1.0, &layer.ln1.1);
        let mut y = layer.sm3.apply(&z, 1);
        gelu(&mut y);
        layer_norm(&mut y, layer.sm3.out, &layer.ln2.0, &layer.ln2.1);
        self.gab.apply(&y, self.heads) // y als [heads, gen]
    }

    /// Köpfe [from, to): scores (= bias, wird überschrieben) und ihre Spalten in mixed.
    fn heads_range(&self, qkv: &[f32], scores: &mut [f32], mixed: P, from: usize, to: usize) {
        let d = self.width;
        let dh = d / self.heads;
        let s3 = 3 * d as isize;
        let scale = 1.0 / (dh as f32).sqrt();
        for (j, h) in (from..to).enumerate() {
            let s = &mut scores[j * 4096..(j + 1) * 4096];
            unsafe {
                // s = bias + scale · q_h k_hᵀ
                mm(64, 64, dh, s.as_mut_ptr(), 64, true,
                   qkv.as_ptr().add(h * dh), 1, s3, qkv.as_ptr().add(d + h * dh), s3, 1, scale);
            }
            softmax_rows(s);
            unsafe {
                mm(64, dh, 64, mixed.0.add(h * dh), d as isize, false,
                   s.as_ptr(), 1, 64, qkv.as_ptr().add(2 * d + h * dh), 1, s3, 1.0);
            }
        }
    }

    fn attention(&self, x: &[f32], layer: &Layer) -> Vec<f32> {
        let d = self.width;
        let (mut bias, qkv) = if mode() == Mode::Own2 {
            rayon::join(|| self.square_bias(x, layer), || layer.qkv.apply(x, 64))
        } else {
            (self.square_bias(x, layer), layer.qkv.apply(x, 64))
        };
        let mut mixed = vec![0f32; 64 * d];
        let mp = P(mixed.as_mut_ptr());
        if mode() == Mode::Own2 {
            let half = self.heads / 2;
            let (a, b) = bias.split_at_mut(half * 4096);
            rayon::join(
                || self.heads_range(&qkv, a, mp, 0, half),
                || self.heads_range(&qkv, b, mp, half, self.heads),
            );
        } else {
            self.heads_range(&qkv, &mut bias, mp, 0, self.heads);
        }
        layer.out.apply(&mixed, 64)
    }

    /// history [64, 96] → Zuglogits 4352 + Wertlogits 3
    fn run(&self, history: &[f32], elo_self: f32, elo_oppo: f32) -> Vec<f32> {
        let d = self.width;
        let mut board = vec![0f32; 64 * self.planes];
        for s in 0..64 {
            board[s * self.planes..(s + 1) * self.planes].copy_from_slice(&history[s * 96..s * 96 + self.planes]);
        }
        let mut constant = self.proj_self.apply(&self.elo(elo_self), 1);
        add(&mut constant, &self.proj_oppo.apply(&self.elo(elo_oppo), 1));
        add(&mut constant, &self.proj_bias);
        let mut x = self.proj_board.apply(&board, 64);
        add_rows(&mut x, &constant);
        for layer in &self.layers {
            let att = self.attention(&x, layer);
            add(&mut x, &att);
            rms_norm(&mut x, d, &layer.norm1);
            let mut hidden = layer.ff1.apply(&x, 64);
            gelu(&mut hidden);
            add(&mut x, &layer.ff2.apply(&hidden, 64));
            rms_norm(&mut x, d, &layer.norm2);
        }
        layer_norm(&mut x, d, &self.norm.0, &self.norm.1);
        let start = self.sq_from.apply(&x, 64);
        let target = self.sq_to.apply(&x, 64);
        let e = self.sq_from.out;
        let mut out = vec![0f32; 4352 + 3];
        unsafe {
            mm(64, 64, e, out.as_mut_ptr(), 64, false, start.as_ptr(), 1, e as isize,
               target.as_ptr(), e as isize, 1, 1.0 / (d as f32).sqrt());
        }
        let promo = self.promo.apply(&target[56 * e..64 * e], 8); // [8, 4]
        let sq = (d as f32).sqrt();
        for a in 0..8 {
            for b in 0..8 {
                for p in 0..4 {
                    out[4096 + a * 32 + b * 4 + p] = out[(48 + a) * 64 + 56 + b] + promo[b * 4 + p] * sq;
                }
            }
        }
        let mut pooled = mean_rows(&x, d);
        layer_norm(&mut pooled, d, &self.last_ln.0, &self.last_ln.1);
        let mut hidden = self.value_hidden.apply(&pooled, 1);
        hidden.iter_mut().for_each(|v| *v = v.max(0.0));
        out[4352..].copy_from_slice(&self.value_out.apply(&hidden, 1));
        out
    }
}

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn cpu_ticks() -> u64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let f: Vec<&str> = stat[stat.rfind(')').unwrap() + 2..].split_whitespace().collect();
    f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("selftest") {
        int8::selftest();
        return;
    }
    let (dir, key) = (&args[1], &args[2]);
    let m = match args[3].as_str() {
        "1" => Mode::Single,
        "gemm2" => Mode::Gemm2,
        "own2" => Mode::Own2,
        other => panic!("Modus? {other}"),
    };
    MODE.set(m).ok();
    let precision = args.get(4).map(String::as_str).unwrap_or("fp32");
    rayon::ThreadPoolBuilder::new().num_threads(2).build_global().unwrap();
    let (w, heads) = Weights::load(&format!("{dir}/{key}.weights"));
    let mut net = Net::new(&w, heads);
    drop(w);
    if precision != "fp32" {
        // w8a8-b32/-b64/-b128: alle Eingaben mit Skalen je Block dieser Größe
        let group: usize = precision.strip_prefix("w8a8-b").and_then(|g| g.parse().ok()).unwrap_or(0);
        let q = |lin: &mut Linear| if group > 0 { lin.quantize_grouped(group) } else { lin.quantize() };
        q(&mut net.proj_board);
        q(&mut net.gab);
        for l in &mut net.layers {
            for lin in [&mut l.qkv, &mut l.out, &mut l.ff1, &mut l.sm2, &mut l.sm3] {
                q(lin);
            }
            if let Some(s) = &mut l.sm1 {
                q(s);
            }
            match precision {
                "w8a8" => l.ff2.quantize(),
                "w8a8-ff2f" => l.ff2.quantize_weights(),
                "w8a8-ff2b" => l.ff2.quantize_grouped(32),
                _ if group > 0 => l.ff2.quantize_grouped(group),
                other => panic!("Genauigkeit? {other}"),
            }
        }
    }
    // DUMP=<datei>: Ausgaben für <dir>/maia_inputs.bin schreiben und beenden (Auswertung in Python)
    if let Ok(dump) = std::env::var("DUMP") {
        let inputs = read_f32(&format!("{dir}/maia_inputs.bin"));
        let elos = read_f32(&format!("{dir}/maia_elos.bin"));
        let mut out = Vec::new();
        for i in 0..elos.len() / 2 {
            for v in net.run(&inputs[i * 6144..(i + 1) * 6144], elos[2 * i], elos[2 * i + 1]) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(dump, out).unwrap();
        return;
    }
    let inputs = read_f32(&format!("{dir}/inputs.bin"));
    let elos = read_f32(&format!("{dir}/elos.bin"));
    let reference = read_f32(&format!("{dir}/{key}.ref"));
    let n = elos.len() / 2;
    let size = 4352 + 3;
    let (mut max_diff, mut same_top, mut max_value_diff) = (0f32, 0, 0f32);
    let top = |v: &[f32]| (0..4352).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    for i in 0..n {
        let out = net.run(&inputs[i * 6144..(i + 1) * 6144], elos[2 * i], elos[2 * i + 1]);
        let r = &reference[i * size..(i + 1) * size];
        for j in 0..4352 {
            max_diff = max_diff.max((out[j] - r[j]).abs());
        }
        for j in 4352..size {
            max_value_diff = max_value_diff.max((out[j] - r[j]).abs());
        }
        same_top += (top(&out) == top(r)) as usize;
    }
    let (t0, c0, rounds) = (Instant::now(), cpu_ticks(), 3);
    for _ in 0..rounds {
        for i in 0..n {
            std::hint::black_box(net.run(&inputs[i * 6144..(i + 1) * 6144], elos[2 * i], elos[2 * i + 1]));
        }
    }
    let calls = (rounds * n) as f64;
    let wall = t0.elapsed().as_secs_f64() / calls * 1000.0;
    let cpu = (cpu_ticks() - c0) as f64 * 10.0 / calls;
    println!(
        "rust {key} {} {precision}: {wall:.2} ms/Frage, CPU {cpu:.2} ms | Top-Zug {same_top}/{n}, Abw. Züge {max_diff:.1e}, Wert {max_value_diff:.1e}",
        args[3]
    );
}
