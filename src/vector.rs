use std::fmt;
use std::ops::{Add, Sub, Neg, Index, IndexMut};
use crate::LinAlgError;

#[derive(Debug, Clone, PartialEq)]
pub struct VecN {
    pub data: Vec<f64>,
}

impl VecN {
    pub fn new(data: Vec<f64>) -> Self { VecN { data } }
    pub fn zeros(n: usize)     -> Self { VecN { data: vec![0.0; n] } }
    pub fn ones(n: usize)      -> Self { VecN { data: vec![1.0; n] } }
    pub fn len(&self)          -> usize { self.data.len() }
    pub fn is_empty(&self)     -> bool  { self.data.is_empty() }

    fn check_same_len(&self, other: &VecN) -> Result<(), LinAlgError> {
        if self.len() != other.len() {
            Err(LinAlgError::DimensionMismatch {
                expected: (self.len(), 1), got: (other.len(), 1)
            })
        } else { Ok(()) }
    }

    /// Prodotto scalare.
    pub fn dot(&self, other: &VecN) -> Result<f64, LinAlgError> {
        self.check_same_len(other)?;
        Ok(self.data.iter().zip(&other.data).map(|(a, b)| a * b).sum())
    }

    /// Norma euclidea L2.
    pub fn norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Norma L1 (Manhattan).
    pub fn norm_l1(&self) -> f64 {
        self.data.iter().map(|x| x.abs()).sum()
    }

    /// Norma L∞ (massimo assoluto).
    pub fn norm_linf(&self) -> f64 {
        self.data.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }

    /// Versore (vettore normalizzato).
    pub fn normalize(&self) -> Result<VecN, LinAlgError> {
        let n = self.norm();
        if n < 1e-15 { return Err(LinAlgError::SingularMatrix); }
        Ok(self.scale(1.0 / n))
    }

    /// Moltiplicazione per scalare.
    pub fn scale(&self, s: f64) -> VecN {
        VecN::new(self.data.iter().map(|x| x * s).collect())
    }

    /// Prodotto vettoriale 3D.
    pub fn cross(&self, other: &VecN) -> Result<VecN, LinAlgError> {
        if self.len() != 3 || other.len() != 3 {
            return Err(LinAlgError::DimensionMismatch {
                expected: (3, 1), got: (self.len(), 1),
            });
        }
        let (a, b) = (&self.data, &other.data);
        Ok(VecN::new(vec![
            a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0],
        ]))
    }

    /// Distanza euclidea.
    pub fn distance(&self, other: &VecN) -> Result<f64, LinAlgError> {
        self.check_same_len(other)?;
        Ok(VecN::new(self.data.iter().zip(&other.data).map(|(a,b)| a-b).collect()).norm())
    }

    /// Proiezione di `self` su `onto`.
    pub fn project_onto(&self, onto: &VecN) -> Result<VecN, LinAlgError> {
        let s = self.dot(onto)? / onto.dot(onto)?;
        Ok(onto.scale(s))
    }

    /// Angolo (in radianti) tra due vettori.
    pub fn angle(&self, other: &VecN) -> Result<f64, LinAlgError> {
        let cos = self.dot(other)? / (self.norm() * other.norm());
        Ok(cos.clamp(-1.0, 1.0).acos())
    }

    pub fn sum(&self)  -> f64 { self.data.iter().sum() }
    pub fn mean(&self) -> f64 { self.sum() / self.len() as f64 }
    pub fn min(&self)  -> f64 { self.data.iter().cloned().fold(f64::INFINITY, f64::min) }
    pub fn max(&self)  -> f64 { self.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max) }
}

impl Add for &VecN {
    type Output = Result<VecN, LinAlgError>;
    fn add(self, rhs: &VecN) -> Self::Output {
        self.check_same_len(rhs)?;
        Ok(VecN::new(self.data.iter().zip(&rhs.data).map(|(a,b)| a+b).collect()))
    }
}

impl Sub for &VecN {
    type Output = Result<VecN, LinAlgError>;
    fn sub(self, rhs: &VecN) -> Self::Output {
        self.check_same_len(rhs)?;
        Ok(VecN::new(self.data.iter().zip(&rhs.data).map(|(a,b)| a-b).collect()))
    }
}

impl Neg for VecN {
    type Output = VecN;
    fn neg(self) -> VecN {
        VecN::new(self.data.iter().map(|x| -x).collect())
    }
}

impl Index<usize> for VecN {
    type Output = f64;
    fn index(&self, i: usize) -> &f64 { &self.data[i] }
}

impl IndexMut<usize> for VecN {
    fn index_mut(&mut self, i: usize) -> &mut f64 { &mut self.data[i] }
}

impl fmt::Display for VecN {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "[")?;
        for (i, v) in self.data.iter().enumerate() {
            if i > 0 { write!(f, ", ")?; }
            write!(f, "{:.4}", v)?;
        }
        write!(f, "]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_linf_con_negativi() {
        // La norma L∞ è il massimo dei valori assoluti: qui deve essere 5, non 2.
        let v = VecN::new(vec![-5.0, 2.0, -1.0]);
        assert_eq!(v.norm_linf(), 5.0);
    }
}
