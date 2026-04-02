//! Csc: Compressed Sparse Columns format.

use crate::traits::{IndexType, NumericType};

/// Standard Compressed Sparse Columns (CSC) storage.
///
/// For a matrix with `ncol` columns and `nnz` nonzeros:
/// - `col_ptrs`: length `ncol + 1`, where `col_ptrs[j]..col_ptrs[j+1]` indexes column j
/// - `row_inds`: length `nnz`, row indices
/// - `values`: length `nnz`, numerical values
#[derive(Debug, Clone)]
pub struct Csc<IT: IndexType, NT: NumericType> {
    pub col_ptrs: Vec<IT>,
    pub row_inds: Vec<IT>,
    pub values: Vec<NT>,
    nrow: IT,
    ncol: IT,
}

impl<IT: IndexType, NT: NumericType> Csc<IT, NT> {
    /// Create an empty CSC matrix.
    pub fn new(nrow: IT, ncol: IT) -> Self {
        let nc = ncol.as_usize();
        Csc {
            col_ptrs: vec![IT::zero(); nc + 1],
            row_inds: Vec::new(),
            values: Vec::new(),
            nrow,
            ncol,
        }
    }

    /// Create from raw arrays.
    pub fn from_raw(
        nrow: IT,
        ncol: IT,
        col_ptrs: Vec<IT>,
        row_inds: Vec<IT>,
        values: Vec<NT>,
    ) -> Self {
        debug_assert_eq!(col_ptrs.len(), ncol.as_usize() + 1);
        debug_assert_eq!(row_inds.len(), values.len());
        Csc {
            col_ptrs,
            row_inds,
            values,
            nrow,
            ncol,
        }
    }

    /// Create from a sorted vector of (row, col, value) tuples.
    pub fn from_sorted_tuples(nrow: IT, ncol: IT, tuples: &[(IT, IT, NT)]) -> Self {
        let nc = ncol.as_usize();
        let nnz = tuples.len();
        let mut col_ptrs = vec![IT::zero(); nc + 1];
        let mut row_inds = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);

        for &(r, c, v) in tuples {
            col_ptrs[c.as_usize() + 1] = col_ptrs[c.as_usize() + 1] + IT::one();
            row_inds.push(r);
            values.push(v);
        }

        for i in 1..=nc {
            col_ptrs[i] = col_ptrs[i] + col_ptrs[i - 1];
        }

        Csc {
            col_ptrs,
            row_inds,
            values,
            nrow,
            ncol,
        }
    }

    pub fn nrow(&self) -> IT {
        self.nrow
    }

    pub fn ncol(&self) -> IT {
        self.ncol
    }

    pub fn nnz(&self) -> usize {
        self.row_inds.len()
    }

    /// Iterate over nonzeros in column `j`.
    pub fn col_iter(&self, j: usize) -> impl Iterator<Item = (IT, &NT)> {
        let start = self.col_ptrs[j].as_usize();
        let end = self.col_ptrs[j + 1].as_usize();
        self.row_inds[start..end]
            .iter()
            .zip(&self.values[start..end])
            .map(|(&r, v)| (r, v))
    }

    /// Number of nonzeros in column `j`.
    pub fn col_nnz(&self, j: usize) -> usize {
        let start = self.col_ptrs[j].as_usize();
        let end = self.col_ptrs[j + 1].as_usize();
        end - start
    }

    /// Transpose to CSC of the transposed matrix (equivalent to CSR of original).
    pub fn transpose(&self) -> Csc<IT, NT> {
        let new_ncol = self.nrow;
        let new_nrow = self.ncol;
        let nc = new_ncol.as_usize();
        let nnz = self.nnz();

        let mut col_ptrs = vec![IT::zero(); nc + 1];
        // Count entries per new column (= original row)
        for &r in &self.row_inds {
            col_ptrs[r.as_usize() + 1] = col_ptrs[r.as_usize() + 1] + IT::one();
        }
        for i in 1..=nc {
            col_ptrs[i] = col_ptrs[i] + col_ptrs[i - 1];
        }

        let mut row_inds = vec![IT::zero(); nnz];
        let mut values = vec![NT::default(); nnz];
        let mut pos = col_ptrs.clone();

        for j in 0..self.ncol.as_usize() {
            let start = self.col_ptrs[j].as_usize();
            let end = self.col_ptrs[j + 1].as_usize();
            for idx in start..end {
                let r = self.row_inds[idx].as_usize();
                let dest = pos[r].as_usize();
                row_inds[dest] = IT::from_usize(j);
                values[dest] = self.values[idx];
                pos[r] = pos[r] + IT::one();
            }
        }

        Csc {
            col_ptrs,
            row_inds,
            values,
            nrow: new_nrow,
            ncol: new_ncol,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_sorted_tuples() {
        // 3x3 matrix with entries at (0,0)=1, (1,0)=2, (0,2)=3
        let tuples = vec![(0i64, 0i64, 1.0f64), (1, 0, 2.0), (0, 2, 3.0)];
        let csc = Csc::from_sorted_tuples(3, 3, &tuples);
        assert_eq!(csc.nnz(), 3);
        assert_eq!(csc.col_nnz(0), 2);
        assert_eq!(csc.col_nnz(1), 0);
        assert_eq!(csc.col_nnz(2), 1);
    }

    #[test]
    fn test_transpose() {
        let tuples = vec![(0i64, 0i64, 1.0f64), (1, 0, 2.0), (0, 2, 3.0)];
        let csc = Csc::from_sorted_tuples(3, 3, &tuples);
        let transposed = csc.transpose();
        assert_eq!(transposed.nrow(), 3);
        assert_eq!(transposed.ncol(), 3);
        assert_eq!(transposed.nnz(), 3);
        // Original: (0,0), (1,0), (0,2) → Transposed: (0,0), (0,1), (2,0)
        // Column 0 of transpose has rows {0, 2}, column 1 has row {0}
        assert_eq!(transposed.col_nnz(0), 2);
        assert_eq!(transposed.col_nnz(1), 1);
    }
}
