//! SpParMat: Distributed sparse matrix on a 2D processor grid.
//!
//! This is the primary distributed data structure in CombBLAS. The matrix
//! is distributed across a 2D processor grid using a 2D block decomposition.
//! Each process stores its local submatrix using a sequential sparse format (DER).

use crate::dist::comm_grid::CommGrid;
use crate::dist::fully_dist_sp_vec::FullyDistSpVec;
use crate::dist::fully_dist_vec::FullyDistVec;
use crate::semiring::Semiring;
use crate::sparse::sp_dccols::SpDCCols;
use crate::sparse::sp_tuples::SpTuples;
use crate::traits::{IndexType, NumericType, SpMatTrait};

use std::sync::Arc;

/// Dimension specifier for reductions and dimension-wise operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dim {
    Row,
    Column,
}

/// Distributed sparse matrix on a 2D processor grid.
///
/// Template-like parameters:
/// - `IT`: Global index type
/// - `NT`: Numerical value type
/// - `DER`: Local sequential sparse matrix type (e.g., `SpDCCols<IT, NT>`)
///
/// The matrix of dimensions `M × N` is distributed across a `pr × pc` processor
/// grid. Process `(i, j)` stores the local submatrix of rows
/// `[i*M/pr .. (i+1)*M/pr)` and columns `[j*N/pc .. (j+1)*N/pc)`.
#[derive(Debug)]
pub struct SpParMat<IT: IndexType, NT: NumericType> {
    /// Local sequential sparse matrix.
    sp_seq: SpDCCols<IT, NT>,
    /// Communication grid.
    grid: Arc<CommGrid>,
    /// Global number of rows.
    grow: IT,
    /// Global number of columns.
    gcol: IT,
}

impl<IT: IndexType, NT: NumericType> SpParMat<IT, NT> {
    /// Create an empty distributed sparse matrix.
    pub fn new(grid: Arc<CommGrid>) -> Self {
        SpParMat {
            sp_seq: SpDCCols::new(IT::zero(), IT::zero()),
            grid,
            grow: IT::zero(),
            gcol: IT::zero(),
        }
    }

    /// Create from a local sequential matrix and global dimensions.
    pub fn from_local(sp_seq: SpDCCols<IT, NT>, grid: Arc<CommGrid>, grow: IT, gcol: IT) -> Self {
        SpParMat {
            sp_seq,
            grid,
            grow,
            gcol,
        }
    }

    /// Create from distributed tuples (each process provides its local tuples).
    pub fn from_tuples(
        grid: Arc<CommGrid>,
        grow: IT,
        gcol: IT,
        tuples: Vec<(IT, IT, NT)>,
    ) -> Self {
        let pr = grid.grid_rows() as usize;
        let pc = grid.grid_cols() as usize;
        let my_row = grid.proc_row() as usize;
        let my_col = grid.proc_col() as usize;

        let total_m = grow.as_usize();
        let total_n = gcol.as_usize();

        // Compute local dimensions
        let local_m = local_dim(total_m, pr, my_row);
        let local_n = local_dim(total_n, pc, my_col);
        let row_offset = local_offset(total_m, pr, my_row);
        let col_offset = local_offset(total_n, pc, my_col);

        // Convert global indices to local
        let local_tuples: Vec<(IT, IT, NT)> = tuples
            .into_iter()
            .map(|(r, c, v)| {
                (
                    IT::from_usize(r.as_usize() - row_offset),
                    IT::from_usize(c.as_usize() - col_offset),
                    v,
                )
            })
            .collect();

        let sp = SpTuples::from_tuples(
            IT::from_usize(local_m),
            IT::from_usize(local_n),
            local_tuples,
            false,
        );
        let sp_seq = SpDCCols::from_tuples(&sp);

        SpParMat {
            sp_seq,
            grid,
            grow,
            gcol,
        }
    }

    /// Global number of rows.
    pub fn nrow(&self) -> IT {
        self.grow
    }

    /// Global number of columns.
    pub fn ncol(&self) -> IT {
        self.gcol
    }

    /// Global number of nonzeros (sum across all processes).
    pub fn nnz(&self) -> IT {
        // In a distributed setting, this would use MPI_Allreduce
        // For now, return local nnz (correct for single-process)
        self.sp_seq.nnz()
    }

    /// Reference to the local sequential matrix.
    pub fn local_mat(&self) -> &SpDCCols<IT, NT> {
        &self.sp_seq
    }

    /// Mutable reference to the local sequential matrix.
    pub fn local_mat_mut(&mut self) -> &mut SpDCCols<IT, NT> {
        &mut self.sp_seq
    }

    /// Reference to the communication grid.
    pub fn grid(&self) -> &Arc<CommGrid> {
        &self.grid
    }

    /// Transpose the distributed matrix.
    pub fn transpose(&mut self) {
        std::mem::swap(&mut self.grow, &mut self.gcol);
        self.sp_seq.transpose();
        // In a distributed setting, would also need to redistribute data
        // across the transposed processor grid (swap row/col communicators)
    }

    /// Compute load imbalance: max_local_nnz / avg_local_nnz.
    pub fn load_imbalance(&self) -> f64 {
        // In distributed setting, would use MPI_Allreduce to find max and sum
        // For single process, always balanced
        1.0
    }

    /// Apply a unary operation to all nonzero values.
    pub fn apply<F: Fn(&NT) -> NT>(&mut self, op: F) {
        self.sp_seq.apply(op);
    }

    /// Prune entries matching predicate.
    pub fn prune<F: Fn(&NT) -> bool>(&mut self, pred: F) {
        self.sp_seq.prune(pred);
    }

    /// Remove self-loops (diagonal entries).
    pub fn remove_loops(&mut self) {
        let row_offset = self.local_row_offset();
        let col_offset = self.local_col_offset();

        // Convert to tuples, filter, convert back
        let tuples = self.sp_seq.to_tuples();
        let filtered: Vec<(IT, IT, NT)> = tuples
            .into_tuples()
            .into_iter()
            .filter(|(r, c, _)| {
                r.as_usize() + row_offset != c.as_usize() + col_offset
            })
            .collect();

        let new_tuples = SpTuples::from_tuples(
            self.sp_seq.nrow(),
            self.sp_seq.ncol(),
            filtered,
            false,
        );
        self.sp_seq = SpDCCols::from_tuples(&new_tuples);
    }

    /// Element-wise multiply with another distributed matrix.
    pub fn ewise_mult<F: Fn(&NT, &NT) -> NT>(&self, other: &SpParMat<IT, NT>, op: F) -> Self {
        let result = self.sp_seq.ewise_mult(&other.sp_seq, op);
        SpParMat {
            sp_seq: result,
            grid: self.grid.clone(),
            grow: self.grow,
            gcol: self.gcol,
        }
    }

    /// Reduce along a dimension.
    ///
    /// - `Dim::Column`: reduce each row (result is a vector of length nrow)
    /// - `Dim::Row`: reduce each column (result is a vector of length ncol)
    pub fn reduce<F: Fn(NT, NT) -> NT + Clone>(
        &self,
        dim: Dim,
        op: F,
        identity: NT,
    ) -> FullyDistVec<IT, NT> {
        let tuples = self.sp_seq.to_tuples();
        match dim {
            Dim::Column => {
                // Reduce across columns → one value per row
                let nrows = self.sp_seq.nrow().as_usize();
                let mut result = vec![identity; nrows];
                for &(r, _, v) in tuples.tuples() {
                    result[r.as_usize()] = op.clone()(result[r.as_usize()], v);
                }
                // In distributed setting, would need AllReduce across row communicator
                FullyDistVec::from_local(result)
            }
            Dim::Row => {
                // Reduce across rows → one value per column
                let ncols = self.sp_seq.ncol().as_usize();
                let mut result = vec![identity; ncols];
                for &(_, c, v) in tuples.tuples() {
                    result[c.as_usize()] = op.clone()(result[c.as_usize()], v);
                }
                FullyDistVec::from_local(result)
            }
        }
    }

    /// Find all nonzeros and return (row_indices, col_indices, values).
    pub fn find(
        &self,
    ) -> (
        FullyDistVec<IT, IT>,
        FullyDistVec<IT, IT>,
        FullyDistVec<IT, NT>,
    )
    where
        IT: NumericType,
    {
        let row_offset = self.local_row_offset();
        let col_offset = self.local_col_offset();
        let tuples = self.sp_seq.to_tuples();

        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();

        for &(r, c, v) in tuples.tuples() {
            rows.push(IT::from_usize(r.as_usize() + row_offset));
            cols.push(IT::from_usize(c.as_usize() + col_offset));
            vals.push(v);
        }

        (
            FullyDistVec::from_local(rows),
            FullyDistVec::from_local(cols),
            FullyDistVec::from_local(vals),
        )
    }

    /// Print matrix info (dimensions, nnz, load imbalance).
    pub fn print_info(&self) {
        let nnz = self.nnz();
        println!(
            "SpParMat: {} x {}, nnz = {}, grid = {}x{}",
            self.grow.as_usize(),
            self.gcol.as_usize(),
            nnz.as_usize(),
            self.grid.grid_rows(),
            self.grid.grid_cols(),
        );
    }

    // Helper: compute local row offset for this process.
    fn local_row_offset(&self) -> usize {
        let total = self.grow.as_usize();
        let pr = self.grid.grid_rows() as usize;
        let my_row = self.grid.proc_row() as usize;
        local_offset(total, pr, my_row)
    }

    // Helper: compute local column offset for this process.
    fn local_col_offset(&self) -> usize {
        let total = self.gcol.as_usize();
        let pc = self.grid.grid_cols() as usize;
        let my_col = self.grid.proc_col() as usize;
        local_offset(total, pc, my_col)
    }
}

/// Compute the local dimension for block `idx` out of `nblocks` total,
/// distributing `total` as evenly as possible.
fn local_dim(total: usize, nblocks: usize, idx: usize) -> usize {
    total / nblocks + if idx < total % nblocks { 1 } else { 0 }
}

/// Compute the starting offset for block `idx`.
fn local_offset(total: usize, nblocks: usize, idx: usize) -> usize {
    let base = total / nblocks;
    let remainder = total % nblocks;
    if idx < remainder {
        idx * (base + 1)
    } else {
        remainder * (base + 1) + (idx - remainder) * base
    }
}

/// Sparse matrix-dense vector multiplication (SpMV).
///
/// Computes y = A * x using the given semiring.
/// In a distributed setting, this uses the SUMMA-like algorithm:
/// 1. Broadcast x segments along processor columns
/// 2. Local SpMV
/// 3. Reduce results along processor rows
pub fn spmv_dense<IT, NT, SR>(
    mat: &SpParMat<IT, NT>,
    x: &FullyDistVec<IT, NT>,
) -> FullyDistVec<IT, NT>
where
    IT: IndexType,
    NT: NumericType,
    SR: Semiring<NT>,
{
    // Single-process implementation
    let local_m = mat.local_mat().nrow().as_usize();
    let mut result = vec![SR::id(); local_m];

    if let Some(dcsc) = mat.local_mat().dcsc() {
        for col in dcsc.col_iter() {
            let col_idx = col.col_id.as_usize();
            if col_idx < x.local_len() {
                let x_val = x.get_local(col_idx);
                for (&row, &val) in col.row_inds.iter().zip(col.values.iter()) {
                    let product = SR::multiply(&val, &x_val);
                    result[row.as_usize()] = SR::add(&result[row.as_usize()], &product);
                }
            }
        }
    }

    FullyDistVec::from_local(result)
}

/// Sparse matrix-sparse vector multiplication (SpMSpV).
///
/// Computes y = A * x where x is sparse.
pub fn spmv_sparse<IT, NT, SR>(
    mat: &SpParMat<IT, NT>,
    x: &FullyDistSpVec<IT, NT>,
) -> FullyDistSpVec<IT, NT>
where
    IT: IndexType,
    NT: NumericType,
    SR: Semiring<NT>,
{
    let local_m = mat.local_mat().nrow().as_usize();
    let mut result = vec![None; local_m];

    if let Some(dcsc) = mat.local_mat().dcsc() {
        for (&x_idx, &x_val) in x.indices().iter().zip(x.values().iter()) {
            let col_idx = x_idx.as_usize();
            // Find this column in the DCSC
            if let Some(col_pos) = dcsc.find_col(IT::from_usize(col_idx)) {
                let col = dcsc.col_at(col_pos);
                for (&row, &val) in col.row_inds.iter().zip(col.values.iter()) {
                    let product = SR::multiply(&val, &x_val);
                    let r = row.as_usize();
                    result[r] = Some(match result[r] {
                        Some(existing) => SR::add(&existing, &product),
                        None => product,
                    });
                }
            }
        }
    }

    let mut ind = Vec::new();
    let mut num = Vec::new();
    for (i, v) in result.into_iter().enumerate() {
        if let Some(val) = v {
            if val != SR::id() {
                ind.push(IT::from_usize(i));
                num.push(val);
            }
        }
    }

    FullyDistSpVec::from_local(ind, num, mat.nrow())
}

/// Sparse matrix-matrix multiplication (SpGEMM).
///
/// Computes C = A * B using the given semiring.
/// Uses a column-by-column approach (DCSC × DCSC).
pub fn spgemm<IT, NT, SR>(
    a: &SpParMat<IT, NT>,
    b: &SpParMat<IT, NT>,
) -> SpParMat<IT, NT>
where
    IT: IndexType,
    NT: NumericType,
    SR: Semiring<NT>,
{
    // Single-process sequential SpGEMM via sparse accumulator
    let a_local = a.local_mat();
    let b_local = b.local_mat();
    let m = a_local.nrow().as_usize();
    let n = b_local.ncol().as_usize();

    let mut result_tuples: Vec<(IT, IT, NT)> = Vec::new();

    // Column-by-column: for each column j of B, compute column j of C
    if let Some(b_dcsc) = b_local.dcsc() {
        for b_col in b_dcsc.col_iter() {
            let j = b_col.col_id;

            // Sparse accumulator for column j of C
            let mut spa: Vec<Option<NT>> = vec![None; m];

            // For each nonzero b[k,j] in column j of B
            for (&k, &b_val) in b_col.row_inds.iter().zip(b_col.values.iter()) {
                // Scatter column k of A, scaled by b[k,j]
                if let Some(a_dcsc) = a_local.dcsc() {
                    if let Some(a_col_pos) = a_dcsc.find_col(k) {
                        let a_col = a_dcsc.col_at(a_col_pos);
                        for (&i, &a_val) in a_col.row_inds.iter().zip(a_col.values.iter()) {
                            let product = SR::multiply(&a_val, &b_val);
                            let row = i.as_usize();
                            spa[row] = Some(match spa[row] {
                                Some(existing) => SR::add(&existing, &product),
                                None => product,
                            });
                        }
                    }
                }
            }

            // Gather nonzeros from SPA into result
            for (i, val) in spa.into_iter().enumerate() {
                if let Some(v) = val {
                    if v != SR::id() {
                        result_tuples.push((IT::from_usize(i), j, v));
                    }
                }
            }
        }
    }

    let tuples = SpTuples::from_tuples(
        IT::from_usize(m),
        IT::from_usize(n),
        result_tuples,
        false,
    );
    let sp_seq = SpDCCols::from_tuples(&tuples);

    SpParMat::from_local(sp_seq, a.grid().clone(), a.nrow(), b.ncol())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_local_dim_offset() {
        // 10 elements across 3 blocks: [4, 3, 3]
        assert_eq!(local_dim(10, 3, 0), 4);
        assert_eq!(local_dim(10, 3, 1), 3);
        assert_eq!(local_dim(10, 3, 2), 3);

        assert_eq!(local_offset(10, 3, 0), 0);
        assert_eq!(local_offset(10, 3, 1), 4);
        assert_eq!(local_offset(10, 3, 2), 7);
    }
}
