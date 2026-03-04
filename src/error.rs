use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum LinAlgError {
    DimensionMismatch { expected: (usize, usize), got: (usize, usize) },
    NotSquare,
    SingularMatrix,
    EmptyInput,
    ConvergenceFailure,
}

impl fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            LinAlgError::DimensionMismatch { expected, got } =>
                write!(f, "Dimensione errata: attesa {:?}, ottenuta {:?}", expected, got),
            LinAlgError::NotSquare        => write!(f, "La matrice deve essere quadrata"),
            LinAlgError::SingularMatrix   => write!(f, "Matrice singolare (non invertibile)"),
            LinAlgError::EmptyInput       => write!(f, "Input vuoto"),
            LinAlgError::ConvergenceFailure => write!(f, "Algoritmo non convergente"),
        }
    }
}

impl std::error::Error for LinAlgError {}
