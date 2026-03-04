use std::fmt;
use std::ops::{Add, Sub, Index, IndexMut};
use crate::{LinAlgError, VecN};

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub(crate) data: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Matrix { rows, cols, data }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Matrix { rows, cols, data: vec![1.0; rows * cols] }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n { m[(i, i)] = 1.0; }
        m
    }

    /// Crea la matrice da un array di righe.
    pub fn from_rows(rows: &[VecN]) -> Result<Self, LinAlgError> {
        if rows.is_empty() { return Err(LinAlgError::EmptyInput); }
        let cols = rows[0].len();
        if rows.iter().any(|r| r.len() != cols) {
            return Err(LinAlgError::DimensionMismatch { expected: (0, cols), got: (0, 0) });
        }
        Ok(Matrix::new(rows.len(), cols,
            rows.iter().flat_map(|r| r.data.iter().cloned()).collect()))
    }

    /// Crea la matrice da un array di colonne.
    pub fn from_cols(cols: &[VecN]) -> Result<Self, LinAlgError> {
        Matrix::from_rows(cols).map(|m| m.transpose())
    }

    pub fn get(&self, i: usize, j: usize) -> f64  { self.data[i * self.cols + j] }
    pub fn set(&mut self, i: usize, j: usize, v: f64) { self.data[i * self.cols + j] = v; }

    pub fn row(&self, i: usize) -> VecN {
        VecN::new(self.data[i * self.cols..(i + 1) * self.cols].to_vec())
    }

    pub fn col(&self, j: usize) -> VecN {
        VecN::new((0..self.rows).map(|i| self.get(i, j)).collect())
    }

    pub fn is_square(&self) -> bool { self.rows == self.cols }

    pub fn transpose(&self) -> Matrix {
        let mut t = Matrix::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols { t[(j, i)] = self[(i, j)]; }
        }
        t
    }

    pub fn scale(&self, s: f64) -> Matrix {
        Matrix::new(self.rows, self.cols, self.data.iter().map(|x| x * s).collect())
    }

    /// Prodotto matrice-vettore Ax.
    pub fn mul_vec(&self, x: &VecN) -> Result<VecN, LinAlgError> {
        if self.cols != x.len() {
            return Err(LinAlgError::DimensionMismatch {
                expected: (self.rows, self.cols), got: (x.len(), 1)
            });
        }
        Ok(VecN::new((0..self.rows).map(|i| self.row(i).dot(x).unwrap()).collect()))
    }

    /// Prodotto matriciale A·B.
    pub fn mul_mat(&self, b: &Matrix) -> Result<Matrix, LinAlgError> {
        if self.cols != b.rows {
            return Err(LinAlgError::DimensionMismatch {
                expected: (self.rows, self.cols), got: (b.rows, b.cols)
            });
        }
        let mut c = Matrix::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            for j in 0..b.cols {
                c[(i, j)] = (0..self.cols).map(|k| self[(i,k)] * b[(k,j)]).sum();
            }
        }
        Ok(c)
    }

    /// Traccia.
    pub fn trace(&self) -> Result<f64, LinAlgError> {
        if !self.is_square() { return Err(LinAlgError::NotSquare); }
        Ok((0..self.rows).map(|i| self[(i, i)]).sum())
    }

    /// Norma di Frobenius.
    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Norma infinita (massimo somma righe).
    pub fn norm_inf(&self) -> f64 {
        (0..self.rows)
            .map(|i| (0..self.cols).map(|j| self[(i,j)].abs()).sum::<f64>())
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Determinante (usa LU interno).
    pub fn det(&self) -> Result<f64, LinAlgError> {
        if !self.is_square() { return Err(LinAlgError::NotSquare); }
        crate::decomposition::det_via_lu(self)
    }

    /// Sottomatrice senza riga `r` e colonna `c`.
    pub fn minor(&self, r: usize, c: usize) -> Matrix {
        let data = self.data.iter().enumerate()
            .filter(|(k, _)| k / self.cols != r && k % self.cols != c)
            .map(|(_, v)| *v)
            .collect();
        Matrix::new(self.rows - 1, self.cols - 1, data)
    }

    /// Inversa (Gauss-Jordan).
    pub fn inverse(&self) -> Result<Matrix, LinAlgError> {
        if !self.is_square() { return Err(LinAlgError::NotSquare); }
        let n = self.rows;
        let mut aug = Matrix::zeros(n, 2 * n);
        for i in 0..n {
            for j in 0..n { aug[(i, j)] = self[(i, j)]; }
            aug[(i, n + i)] = 1.0;
        }
        gauss_jordan(&mut aug, n)?;
        let mut inv = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n { inv[(i, j)] = aug[(i, n + j)]; }
        }
        Ok(inv)
    }

    /// Risolve Ax = b (eliminazione gaussiana con pivot).
    pub fn solve(&self, b: &VecN) -> Result<VecN, LinAlgError> {
        if !self.is_square() { return Err(LinAlgError::NotSquare); }
        if self.rows != b.len() {
            return Err(LinAlgError::DimensionMismatch {
                expected: (self.rows, 1), got: (b.len(), 1)
            });
        }
        let n = self.rows;
        let mut a = self.clone();
        let mut rhs = b.data.clone();

        for k in 0..n {
            let pivot = (k..n)
                .max_by(|&i, &j| a[(i,k)].abs().partial_cmp(&a[(j,k)].abs()).unwrap())
                .unwrap();
            if a[(pivot, k)].abs() < 1e-12 { return Err(LinAlgError::SingularMatrix); }
            for j in 0..n { a.data.swap(k*n+j, pivot*n+j); }
            rhs.swap(k, pivot);
            for i in (k+1)..n {
                let f = a[(i,k)] / a[(k,k)];
                for j in k..n { let v = a[(k,j)]; a[(i,j)] -= f * v; }
                rhs[i] -= f * rhs[k];
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let s: f64 = (i+1..n).map(|j| a[(i,j)] * x[j]).sum();
            x[i] = (rhs[i] - s) / a[(i,i)];
        }
        Ok(VecN::new(x))
    }

    /// Controlla se la matrice è simmetrica entro una tolleranza.
    pub fn is_symmetric(&self, tol: f64) -> bool {
        if !self.is_square() { return false; }
        for i in 0..self.rows {
            for j in 0..i {
                if (self[(i,j)] - self[(j,i)]).abs() > tol { return false; }
            }
        }
        true
    }
}

/// Eliminazione Gauss-Jordan su matrice aumentata [A | I].
fn gauss_jordan(aug: &mut Matrix, n: usize) -> Result<(), LinAlgError> {
    let cols = aug.cols;
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| aug[(i,col)].abs().partial_cmp(&aug[(j,col)].abs()).unwrap())
            .unwrap();
        if aug[(pivot, col)].abs() < 1e-12 { return Err(LinAlgError::SingularMatrix); }
        for j in 0..cols { aug.data.swap(col*cols+j, pivot*cols+j); }
        let div = aug[(col, col)];
        for j in 0..cols { aug[(col, j)] /= div; }
        for i in 0..n {
            if i == col { continue; }
            let f = aug[(i, col)];
            for j in 0..cols { let v = aug[(col,j)]; aug[(i,j)] -= f * v; }
        }
    }
    Ok(())
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    fn index(&self, (i, j): (usize, usize)) -> &f64 { &self.data[i * self.cols + j] }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 { &mut self.data[i * self.cols + j] }
}

impl Add for &Matrix {
    type Output = Result<Matrix, LinAlgError>;
    fn add(self, rhs: &Matrix) -> Self::Output {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(LinAlgError::DimensionMismatch {
                expected: (self.rows, self.cols), got: (rhs.rows, rhs.cols)
            });
        }
        Ok(Matrix::new(self.rows, self.cols,
            self.data.iter().zip(&rhs.data).map(|(a,b)| a+b).collect()))
    }
}

impl Sub for &Matrix {
    type Output = Result<Matrix, LinAlgError>;
    fn sub(self, rhs: &Matrix) -> Self::Output {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(LinAlgError::DimensionMismatch {
                expected: (self.rows, self.cols), got: (rhs.rows, rhs.cols)
            });
        }
        Ok(Matrix::new(self.rows, self.cols,
            self.data.iter().zip(&rhs.data).map(|(a,b)| a-b).collect()))
    }
}

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for i in 0..self.rows {
            write!(f, "│ ")?;
            for j in 0..self.cols { write!(f, "{:9.4}", self[(i,j)])?; }
            writeln!(f, " │")?;
        }
        Ok(())
    }
}
