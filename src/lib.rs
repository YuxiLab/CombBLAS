//! CombBLAS: Combinatorial BLAS in Rust
//!
//! A distributed-memory parallel sparse linear algebra library for graph analytics.
//! This is a Rust port of the C++ CombBLAS library, providing:
//!
//! - Sequential sparse matrix formats (COO, CSC, DCSC)
//! - Distributed sparse matrices on 2D processor grids
//! - Distributed dense and sparse vectors
//! - Generalized semiring operations for graph algorithms
//! - Parallel I/O for Matrix Market format

pub mod semiring;
pub mod traits;
pub mod sparse;
pub mod dist;
pub mod algo;
pub mod io;

pub use semiring::*;
pub use traits::*;
pub use sparse::{SpTuples, Dcsc, SpDCCols, Csc};
pub use dist::{CommGrid, SpParMat, FullyDistVec, FullyDistSpVec, spmv_dense, spmv_sparse, spgemm};
