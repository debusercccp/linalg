use crate::{LinAlgError, Matrix, VecN};

// ── Fattorizzazione LU con pivot parziale ─────────────────────────────────

/// Fattorizzazione LU con pivoting parziale.
/// Restituisce `(P, L, U, segno)` tale che **P·A = L·U**.
///
/// - `P` — matrice di permutazione
/// - `L` — triangolare inferiore con 1 sulla diagonale
/// - `U` — triangolare superiore
/// - `segno` — +1 o −1, utile per il calcolo del determinante
pub fn lu(a: &Matrix) -> Result<(Matrix, Matrix, Matrix, f64), LinAlgError> {
    if !a.is_square() { return Err(LinAlgError::NotSquare); }
    let n = a.rows;
    let mut m = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = 1.0_f64;

    for k in 0..n {
        // Pivot massimo nella colonna k
        let piv = (k..n)
            .max_by(|&i, &j| m[(i, k)].abs().partial_cmp(&m[(j, k)].abs()).unwrap())
            .unwrap();

        if m[(piv, k)].abs() < 1e-12 {
            return Err(LinAlgError::SingularMatrix);
        }

        if piv != k {
            for j in 0..n { m.data.swap(k * n + j, piv * n + j); }
            perm.swap(k, piv);
            sign = -sign;
        }

        for i in (k + 1)..n {
            let f = m[(i, k)] / m[(k, k)];
            m[(i, k)] = f;
            for j in (k + 1)..n {
                let v = m[(k, j)];
                m[(i, j)] -= f * v;
            }
        }
    }

    let mut l = Matrix::identity(n);
    let mut u = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i > j { l[(i, j)] = m[(i, j)]; }
            else      { u[(i, j)] = m[(i, j)]; }
        }
    }

    let mut p = Matrix::zeros(n, n);
    for (row, &col) in perm.iter().enumerate() {
        p[(row, col)] = 1.0;
    }

    Ok((p, l, u, sign))
}

/// Determinante tramite LU — usato internamente da `Matrix::det`.
pub(crate) fn det_via_lu(a: &Matrix) -> Result<f64, LinAlgError> {
    match a.rows {
        1 => Ok(a[(0, 0)]),
        2 => Ok(a[(0, 0)] * a[(1, 1)] - a[(0, 1)] * a[(1, 0)]),
        _ => {
            let (_, _, u, sign) = lu(a)?;
            let d: f64 = (0..a.rows).map(|i| u[(i, i)]).product();
            Ok(sign * d)
        }
    }
}

// ── Fattorizzazione QR (Gram-Schmidt modificato) ──────────────────────────

/// Fattorizzazione QR tramite Gram-Schmidt modificato.
/// Restituisce `(Q, R)` tale che **A = Q·R**,
/// con `Q` a colonne ortonormali e `R` triangolare superiore.
pub fn qr(a: &Matrix) -> Result<(Matrix, Matrix), LinAlgError> {
    let m = a.rows;
    let n = a.cols;
    let mut q_cols: Vec<VecN> = Vec::with_capacity(n);

    for j in 0..n {
        let mut v = a.col(j);
        for qi in &q_cols {
            let proj = v.dot(qi)?;
            v = (&v - &qi.scale(proj))?;
        }
        let norm = v.norm();
        if norm < 1e-12 { return Err(LinAlgError::SingularMatrix); }
        q_cols.push(v.scale(1.0 / norm));
    }

    let q = Matrix::from_rows(
        &(0..m)
            .map(|i| VecN::new(q_cols.iter().map(|c| c[i]).collect()))
            .collect::<Vec<_>>(),
    )?;

    let mut r = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            r[(i, j)] = a.col(j).dot(&q_cols[i])?;
        }
    }

    Ok((q, r))
}

// ── Metodo delle potenze (autovalore dominante) ───────────────────────────

/// Calcola l'autovalore dominante e il relativo autovettore
/// tramite il metodo delle potenze.
///
/// - `max_iter` — numero massimo di iterazioni
/// - `tol`      — tolleranza sulla variazione dell'autovalore
pub fn power_iteration(
    a: &Matrix,
    max_iter: usize,
    tol: f64,
) -> Result<(f64, VecN), LinAlgError> {
    if !a.is_square() { return Err(LinAlgError::NotSquare); }
    let n = a.rows;
    let mut v = VecN::new(vec![1.0; n]).normalize()?;

    for _ in 0..max_iter {
        let av      = a.mul_vec(&v)?;
        let new_lam = v.dot(&av)?;
        let new_v   = av.normalize()?;

        // Criterio sul residuo ||A·v - λ·v||: è esattamente ciò che
        // vogliamo garantire, ed è più stretto della sola variazione di λ.
        let residual = (&av - &v.scale(new_lam))?.norm();
        if residual < tol {
            return Ok((new_lam, v));
        }
        v = new_v;
    }
    Err(LinAlgError::ConvergenceFailure)
}

// ── Decomposizione di Cholesky (matrici s.d.p.) ───────────────────────────

/// Fattorizzazione di Cholesky per matrici simmetriche definite positive.
/// Restituisce `L` triangolare inferiore tale che **A = L·Lᵀ**.
pub fn cholesky(a: &Matrix) -> Result<Matrix, LinAlgError> {
    if !a.is_square() { return Err(LinAlgError::NotSquare); }
    let n = a.rows;
    let mut l = Matrix::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[(i, k)] * l[(j, k)]).sum();
            if i == j {
                let v = a[(i, i)] - s;
                if v < 0.0 { return Err(LinAlgError::SingularMatrix); }
                l[(i, j)] = v.sqrt();
            } else {
                l[(i, j)] = (a[(i, j)] - s) / l[(j, j)];
            }
        }
    }
    Ok(l)
}

// ─────────────────────────────────────────────────────────────────────────────
// TEST  —  esegui con `cargo test`
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix;

    fn approx(a: f64, b: f64) -> bool { (a - b).abs() < 1e-8 }

    fn mat_eq(a: &Matrix, b: &Matrix) -> bool {
        a.rows == b.rows
            && a.cols == b.cols
            && (0..a.rows).all(|i| (0..a.cols).all(|j| approx(a[(i, j)], b[(i, j)])))
    }

    // ── LU ───────────────────────────────────────────────────────────────────

    #[test]
    fn test_lu_reconstruction() {
        let a = matrix![[2, 1, 1], [4, 3, 3], [8, 7, 9]];
        let (p, l, u, _) = lu(&a).unwrap();
        // Con pivoting parziale vale P·A = L·U, non A = L·U
        let pa      = p.mul_mat(&a).unwrap();
        let lu_prod = l.mul_mat(&u).unwrap();
        assert!(mat_eq(&lu_prod, &pa), "L·U ≠ P·A");
    }

    #[test]
    fn test_lu_l_unit_lower() {
        let a = matrix![[2, 1], [6, 4]];
        let (_, l, _, _) = lu(&a).unwrap();
        assert!(approx(l[(0, 0)], 1.0), "L diagonale deve essere 1");
        assert!(approx(l[(1, 1)], 1.0), "L diagonale deve essere 1");
        assert!(approx(l[(0, 1)], 0.0), "L sopra-diagonale deve essere 0");
    }

    #[test]
    fn test_lu_u_upper() {
        let a = matrix![[2, 1], [6, 4]];
        let (_, _, u, _) = lu(&a).unwrap();
        assert!(approx(u[(1, 0)], 0.0), "U sotto-diagonale deve essere 0");
    }

    #[test]
    fn test_lu_sign_no_swap() {
        // Nessuno scambio su matrice diagonale → segno = +1
        let a = matrix![[3, 0], [0, 5]];
        let (_, _, _, sign) = lu(&a).unwrap();
        assert!(approx(sign, 1.0));
    }

    #[test]
    fn test_lu_singular() {
        let a = matrix![[1, 2], [2, 4]];
        assert_eq!(lu(&a), Err(LinAlgError::SingularMatrix));
    }

    // ── Determinante ─────────────────────────────────────────────────────────

    #[test]
    fn test_det_2x2() {
        let a = matrix![[1, 2], [3, 4]];
        assert!(approx(a.det().unwrap(), -2.0));
    }

    #[test]
    fn test_det_3x3() {
        let a = matrix![[6, 1, 1], [4, -2, 5], [2, 8, 7]];
        assert!(approx(a.det().unwrap(), -306.0));
    }

    #[test]
    fn test_det_identity() {
        assert!(approx(Matrix::identity(4).det().unwrap(), 1.0));
    }

    // ── QR ───────────────────────────────────────────────────────────────────

    #[test]
    fn test_qr_reconstruction() {
        let a = matrix![[1, 2], [3, 4], [5, 6]];
        let (q, r) = qr(&a).unwrap();
        assert!(mat_eq(&q.mul_mat(&r).unwrap(), &a), "Q·R ≠ A");
    }

    #[test]
    fn test_qr_orthogonality() {
        let a = matrix![[1, 2], [3, 4], [5, 6]];
        let (q, _) = qr(&a).unwrap();
        let qtq = q.transpose().mul_mat(&q).unwrap();
        assert!(mat_eq(&qtq, &Matrix::identity(qtq.rows)), "Qᵀ·Q ≠ I");
    }

    #[test]
    fn test_qr_r_upper_triangular() {
        let a = matrix![[1, 2, 3], [4, 5, 6], [7, 8, 10]];
        let (_, r) = qr(&a).unwrap();
        for i in 1..r.rows {
            for j in 0..i {
                assert!(approx(r[(i, j)], 0.0), "R[{},{}] non è zero", i, j);
            }
        }
    }

    // ── Metodo delle potenze ──────────────────────────────────────────────────

    #[test]
    fn test_power_iteration_eigenvalue() {
        let a = matrix![[7, 0, 0], [0, 3, 0], [0, 0, 1]];
        let (ev, _) = power_iteration(&a, 1000, 1e-10).unwrap();
        assert!(approx(ev, 7.0), "atteso 7.0, ottenuto {}", ev);
    }

    #[test]
    fn test_power_iteration_av_eq_lv() {
        // Verifica A·v ≈ λ·v
        let a = matrix![[5, 0], [0, 2]];
        let (lambda, v) = power_iteration(&a, 1000, 1e-10).unwrap();
        let av = a.mul_vec(&v).unwrap();
        let lv = v.scale(lambda);
        assert!(
            av.data.iter().zip(&lv.data).all(|(x, y)| approx(*x, *y)),
            "A·v ≠ λ·v"
        );
    }

    // ── Cholesky ─────────────────────────────────────────────────────────────

    #[test]
    fn test_cholesky_reconstruction() {
        let a = matrix![[4, 2], [2, 3]];
        let l = cholesky(&a).unwrap();
        assert!(mat_eq(&l.mul_mat(&l.transpose()).unwrap(), &a), "L·Lᵀ ≠ A");
    }

    #[test]
    fn test_cholesky_lower_triangular() {
        let a = matrix![[4, 2], [2, 3]];
        let l = cholesky(&a).unwrap();
        assert!(approx(l[(0, 1)], 0.0), "L[0,1] deve essere 0");
    }

    #[test]
    fn test_cholesky_not_positive_definite() {
        let a = matrix![[-1, 0], [0, 1]];
        assert_eq!(cholesky(&a), Err(LinAlgError::SingularMatrix));
    }

    #[test]
    fn test_cholesky_3x3() {
        let a = matrix![[25, 15, -5], [15, 18, 0], [-5, 0, 11]];
        let l = cholesky(&a).unwrap();
        assert!(mat_eq(&l.mul_mat(&l.transpose()).unwrap(), &a), "Cholesky 3×3 fallita");
    }
}
