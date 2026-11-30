//! Periodic boundary conditions and minimum image convention.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Wrap a coordinate vector `r` back into the primary cubic simulation cell `[0, box_length)`.
#[pyfunction]
#[pyo3(signature = (r, box_length))]
pub fn wrap_pbc(r: [f64; 3], box_length: f64) -> PyResult<[f64; 3]> {
    if box_length <= 0.0 {
        return Err(PyValueError::new_err("Box length must be positive"));
    }

    Ok([
        r[0].rem_euclid(box_length),
        r[1].rem_euclid(box_length),
        r[2].rem_euclid(box_length),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wrap_pbc() {
        let r = [11.5, -2.5, 0.0];
        let res = wrap_pbc(r, 10.0).unwrap();
        assert!((res[0] - 1.5).abs() < 1e-12);
        assert!((res[1] - 7.5).abs() < 1e-12);
        assert!((res[2] - 0.0).abs() < 1e-12);
    }
}
