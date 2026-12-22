use std::fmt;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("shape: {0}")]
    Shape(String),
    #[error("dtype: {0}")]
    DType(String),
    #[error("{backend} backend: {msg}")]
    Backend { backend: &'static str, msg: String },
    #[error("weights: {0}")]
    Weights(String),
    #[error("config: {0}")]
    Config(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("invalid input: {0}")]
    Invalid(String),
    /// A bounded resource (KV blocks) is exhausted; retry after freeing.
    #[error("out of capacity: {0}")]
    Capacity(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub fn shape(msg: impl fmt::Display) -> Self {
        Self::Shape(msg.to_string())
    }
    pub fn invalid(msg: impl fmt::Display) -> Self {
        Self::Invalid(msg.to_string())
    }
    pub fn weights(msg: impl fmt::Display) -> Self {
        Self::Weights(msg.to_string())
    }
    pub fn config(msg: impl fmt::Display) -> Self {
        Self::Config(msg.to_string())
    }
    pub fn unsupported(msg: impl fmt::Display) -> Self {
        Self::Unsupported(msg.to_string())
    }
    pub fn capacity(msg: impl fmt::Display) -> Self {
        Self::Capacity(msg.to_string())
    }
}

/// `ensure!(cond, Variant, "fmt", args..)` returns `Err(Error::Variant(..))`.
#[macro_export]
macro_rules! ensure {
    ($cond:expr, $variant:ident, $($fmt:tt)+) => {
        if !$cond {
            return Err($crate::Error::$variant(format!($($fmt)+)));
        }
    };
}
