pub mod error;
pub mod vector;
pub mod matrix;
pub mod decomposition;

pub use error::LinAlgError;
pub use vector::VecN;
pub use matrix::Matrix;
pub use decomposition::{lu, qr, power_iteration};

/// Crea un `VecN` in modo conciso.
/// ```
/// use linalg::vec_n;
/// let v = vec_n![1.0, 2.0, 3.0];
/// ```
#[macro_export]
macro_rules! vec_n {
    ($($x:expr),+ $(,)?) => {
        $crate::VecN::new(vec![$($x as f64),+])
    };
}

/// Crea una `Matrix` per righe.
/// ```
/// use linalg::matrix;
/// let m = matrix![[1,2],[3,4]];
/// ```
#[macro_export]
macro_rules! matrix {
    ( $( [ $( $x:expr ),+ ] ),+ $(,)? ) => {{
        let rows: Vec<Vec<f64>> = vec![ $( vec![$($x as f64),+] ),+ ];
        let ncols = rows[0].len();
        let data: Vec<f64> = rows.into_iter().flatten().collect();
        let nrows = data.len() / ncols;
        $crate::Matrix::new(nrows, ncols, data)
    }};
}
