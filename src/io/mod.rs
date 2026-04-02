//! I/O routines for sparse matrices and vectors.
//!
//! Supports Matrix Market format (both reading and writing).

mod matrix_market;

pub use matrix_market::{read_matrix_market, write_matrix_market, MmHeader, MmField, MmSymmetry};
