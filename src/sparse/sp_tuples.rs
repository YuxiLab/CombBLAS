//! SpTuples: Coordinate (COO) sparse matrix format.
//!
//! Stores nonzeros as a vector of (row, col, value) tuples.
//! Primary use: I/O, format conversion, and intermediate results.

use crate::traits::{IndexType, NumericType, SpMatTrait};

/// A sparse matrix in coordinate (triplet) format.
///
/// Tuples are stored column-major by default (sorted by column, then row).
#[derive(Debug, Clone)]
pub struct SpTuples<IT: IndexType, NT: NumericType> {
    nrow: IT,
    ncol: IT,
    /// Stored as (row, col, value) triples, sorted by column then row.
    tuples: Vec<(IT, IT, NT)>,
}

impl<IT: IndexType, NT: NumericType> SpTuples<IT, NT> {
    /// Create an empty SpTuples with given dimensions.
    pub fn new(nrow: IT, ncol: IT) -> Self {
        SpTuples {
            nrow,
            ncol,
            tuples: Vec::new(),
        }
    }

    /// Create from a vector of (row, col, value) tuples.
    pub fn from_tuples(nrow: IT, ncol: IT, mut tuples: Vec<(IT, IT, NT)>, sorted: bool) -> Self {
        if !sorted {
            tuples.sort_by(|a, b| {
                a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            });
        }
        SpTuples { nrow, ncol, tuples }
    }

    /// Access the i-th tuple's row index.
    pub fn row(&self, i: usize) -> IT {
        self.tuples[i].0
    }

    /// Access the i-th tuple's column index.
    pub fn col(&self, i: usize) -> IT {
        self.tuples[i].1
    }

    /// Access the i-th tuple's value.
    pub fn val(&self, i: usize) -> NT {
        self.tuples[i].2
    }

    /// Mutable access to the i-th tuple's value.
    pub fn val_mut(&mut self, i: usize) -> &mut NT {
        &mut self.tuples[i].2
    }

    /// Get a reference to all tuples.
    pub fn tuples(&self) -> &[(IT, IT, NT)] {
        &self.tuples
    }

    /// Consume self and return the tuples vector.
    pub fn into_tuples(self) -> Vec<(IT, IT, NT)> {
        self.tuples
    }

    /// Number of stored tuples (nonzeros).
    pub fn len(&self) -> usize {
        self.tuples.len()
    }

    /// Whether there are no stored tuples.
    pub fn is_empty(&self) -> bool {
        self.tuples.is_empty()
    }

    /// Sort tuples by row first, then column.
    pub fn sort_row_based(&mut self) {
        self.tuples.sort_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
    }

    /// Sort tuples by column first, then row (default order).
    pub fn sort_col_based(&mut self) {
        self.tuples.sort_by(|a, b| {
            a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0))
        });
    }

    /// Remove duplicate entries by combining them with the given binary operation.
    pub fn remove_duplicates<F: Fn(NT, NT) -> NT>(&mut self, combine: F) {
        if self.tuples.len() <= 1 {
            return;
        }
        self.sort_col_based();
        let mut write = 0;
        for read in 1..self.tuples.len() {
            if self.tuples[write].0 == self.tuples[read].0
                && self.tuples[write].1 == self.tuples[read].1
            {
                let val = combine(self.tuples[write].2, self.tuples[read].2);
                self.tuples[write].2 = val;
            } else {
                write += 1;
                if write != read {
                    self.tuples[write] = self.tuples[read];
                }
            }
        }
        self.tuples.truncate(write + 1);
    }

    /// Add self-loops (diagonal entries) with the given value.
    pub fn add_loops(&mut self, loopval: NT, replace_existing: bool) {
        let dim = std::cmp::min(self.nrow, self.ncol);
        let mut diag_exists = vec![false; dim.as_usize()];

        if replace_existing {
            for t in &mut self.tuples {
                if t.0 == t.1 {
                    t.2 = loopval;
                    diag_exists[t.0.as_usize()] = true;
                }
            }
        } else {
            for t in &self.tuples {
                if t.0 == t.1 {
                    diag_exists[t.0.as_usize()] = true;
                }
            }
        }

        for i in 0..dim.as_usize() {
            if !diag_exists[i] {
                self.tuples.push((IT::from_usize(i), IT::from_usize(i), loopval));
            }
        }
        self.sort_col_based();
    }

    /// Push a new tuple. Does not maintain sort order.
    pub fn push(&mut self, row: IT, col: IT, val: NT) {
        self.tuples.push((row, col, val));
    }

    /// Iterate over tuples.
    pub fn iter(&self) -> impl Iterator<Item = &(IT, IT, NT)> {
        self.tuples.iter()
    }

    /// Convert to CSC-style column pointers + row indices + values.
    /// Returns (col_ptrs, row_inds, values) where col_ptrs has length ncol+1.
    pub fn to_csc_arrays(&self) -> (Vec<IT>, Vec<IT>, Vec<NT>) {
        let ncol = self.ncol.as_usize();
        let nnz = self.tuples.len();
        let mut col_ptrs = vec![IT::zero(); ncol + 1];
        let mut row_inds = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);

        // Count entries per column
        for t in &self.tuples {
            let c = t.1.as_usize();
            col_ptrs[c + 1] = col_ptrs[c + 1] + IT::one();
        }

        // Prefix sum
        for i in 1..=ncol {
            col_ptrs[i] = col_ptrs[i] + col_ptrs[i - 1];
        }

        // Fill (already sorted by column)
        for t in &self.tuples {
            row_inds.push(t.0);
            values.push(t.2);
        }

        (col_ptrs, row_inds, values)
    }
}

impl<IT: IndexType, NT: NumericType> SpMatTrait<IT, NT> for SpTuples<IT, NT> {
    fn create(essentials: &[IT]) -> Self {
        assert!(essentials.len() >= 2);
        SpTuples::new(essentials[0], essentials[1])
    }

    fn create_from_tuples(_size: IT, nrow: IT, ncol: IT, tuples: Vec<(IT, IT, NT)>) -> Self {
        SpTuples::from_tuples(nrow, ncol, tuples, false)
    }

    fn nrow(&self) -> IT {
        self.nrow
    }

    fn ncol(&self) -> IT {
        self.ncol
    }

    fn nnz(&self) -> IT {
        IT::from_usize(self.tuples.len())
    }

    fn transpose(&mut self) {
        std::mem::swap(&mut self.nrow, &mut self.ncol);
        for t in &mut self.tuples {
            std::mem::swap(&mut t.0, &mut t.1);
        }
        self.sort_col_based();
    }

    fn apply<F: Fn(&NT) -> NT>(&mut self, op: F) {
        for t in &mut self.tuples {
            t.2 = op(&t.2);
        }
    }

    fn prune<F: Fn(&NT) -> bool>(&mut self, pred: F) {
        self.tuples.retain(|t| !pred(&t.2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_empty() {
        let sp: SpTuples<i64, f64> = SpTuples::new(10, 10);
        assert_eq!(sp.nrow(), 10);
        assert_eq!(sp.ncol(), 10);
        assert_eq!(sp.nnz(), 0);
    }

    #[test]
    fn test_from_tuples_sorts() {
        let tuples = vec![(0i64, 2i64, 1.0f64), (1, 0, 2.0), (0, 0, 3.0)];
        let sp = SpTuples::from_tuples(3, 3, tuples, false);
        // Should be sorted by column: (0,0), (1,0), (0,2)
        assert_eq!(sp.col(0), 0);
        assert_eq!(sp.col(1), 0);
        assert_eq!(sp.col(2), 2);
    }

    #[test]
    fn test_remove_duplicates() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (0, 0, 2.0),
            (1, 1, 3.0),
        ];
        let mut sp = SpTuples::from_tuples(2, 2, tuples, false);
        sp.remove_duplicates(|a, b| a + b);
        assert_eq!(sp.len(), 2);
        assert_eq!(sp.val(0), 3.0); // 1.0 + 2.0
    }

    #[test]
    fn test_transpose() {
        let tuples = vec![(0i64, 1i64, 5.0f64)];
        let mut sp = SpTuples::from_tuples(3, 4, tuples, false);
        sp.transpose();
        assert_eq!(sp.nrow(), 4);
        assert_eq!(sp.ncol(), 3);
        assert_eq!(sp.row(0), 1);
        assert_eq!(sp.col(0), 0);
    }

    #[test]
    fn test_to_csc_arrays() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (1, 0, 2.0),
            (0, 2, 3.0),
        ];
        let sp = SpTuples::from_tuples(3, 3, tuples, false);
        let (cp, ri, vals) = sp.to_csc_arrays();
        assert_eq!(cp, vec![0, 2, 2, 3]); // col 0 has 2 entries, col 1 has 0, col 2 has 1
        assert_eq!(ri, vec![0, 1, 0]);
        assert_eq!(vals, vec![1.0, 2.0, 3.0]);
    }
}
