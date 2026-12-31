use alloc::string::String;
use core::fmt;

/// Error returned by WindSplat codec operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Format validation or codec invariant failure.
    Invalid(&'static str),
    /// Dynamic error message (e.g., I/O or backend error).
    Message(String),
}

impl Error {
    #[inline]
    pub const fn invalid(msg: &'static str) -> Self {
        Self::Invalid(msg)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => f.write_str(msg),
            Self::Message(msg) => f.write_str(msg),
        }
    }
}

impl core::error::Error for Error {}

#[cfg(feature = "std")]
impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self::Message(alloc::format!("{err}"))
    }
}

pub type Result<T> = core::result::Result<T, Error>;

#[cold]
#[inline(never)]
fn invalid_err(why: &'static str) -> Error {
    Error::Invalid(why)
}

#[inline(always)]
pub(crate) fn check(ok: bool, why: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid_err(why))
    }
}
