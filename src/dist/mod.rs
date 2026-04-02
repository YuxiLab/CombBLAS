//! Distributed data structures for parallel sparse linear algebra.
//!
//! These types distribute data across MPI processes arranged in a 2D grid.

pub mod comm_grid;
pub mod sp_par_mat;
pub mod fully_dist_vec;
pub mod fully_dist_sp_vec;

pub use comm_grid::CommGrid;
pub use sp_par_mat::{SpParMat, spmv_dense, spmv_sparse, spgemm};
pub use fully_dist_vec::FullyDistVec;
pub use fully_dist_sp_vec::FullyDistSpVec;
