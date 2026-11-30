pub fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * (1.0 + a.abs().max(b.abs()))
}

/// Reference LJ pair energy as a function of r*.
pub fn lj_ref(r: f64) -> f64 {
    let s6 = r.powi(-6);
    4.0 * (s6 * s6 - s6)
}

pub fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}
