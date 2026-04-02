//! Sequential sparse matrix formats.
//!
//! These are the local (per-processor) representations used within
//! the distributed SpParMat. Each format has different trade-offs:
//!
//! - `SpTuples` (COO): Simple coordinate format, good for construction and I/O
//! - `Csc`: Standard Compressed Sparse Columns
//! - `Dcsc`: Double-Compressed Sparse Columns (hypersparse)
//! - `SpDCCols`: High-level wrapper around Dcsc with full SpMat interface

pub mod sp_tuples;
pub mod csc;
pub mod dcsc;
pub mod sp_dccols;

pub use sp_tuples::SpTuples;
pub use csc::Csc;
pub use dcsc::Dcsc;
pub use sp_dccols::SpDCCols;
