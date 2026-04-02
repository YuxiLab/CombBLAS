//! SpDCCols: High-level sparse matrix using Double Compressed Sparse Columns (DCSC).
//!
//! This is the primary local sparse matrix format in CombBLAS, optimized
//! for hypersparse matrices where nnz << nrow * ncol.

use crate::sparse::dcsc::Dcsc;
use crate::sparse::sp_tuples::SpTuples;
use crate::traits::{IndexType, NumericType, SpMatTrait};

/// Sparse matrix stored in Double Compressed Sparse Columns format.
///
/// Wraps a `Dcsc` with matrix dimensions and provides the full `SpMatTrait` interface.
#[derive(Debug, Clone)]
pub struct SpDCCols<IT: IndexType, NT: NumericType> {
    dcsc: Option<Dcsc<IT, NT>>,
    m: IT, // number of rows
    n: IT, // number of columns
    nnz_count: IT,
}

impl<IT: IndexType, NT: NumericType> SpDCCols<IT, NT> {
    /// Create an empty matrix.
    pub fn new(nrow: IT, ncol: IT) -> Self {
        SpDCCols {
            dcsc: None,
            m: nrow,
            n: ncol,
            nnz_count: IT::zero(),
        }
    }

    /// Create from a Dcsc structure.
    pub fn from_dcsc(nrow: IT, ncol: IT, dcsc: Dcsc<IT, NT>) -> Self {
        let nnz = IT::from_usize(dcsc.nz);
        SpDCCols {
            dcsc: if dcsc.nz > 0 { Some(dcsc) } else { None },
            m: nrow,
            n: ncol,
            nnz_count: nnz,
        }
    }

    /// Create from SpTuples (converting COO to DCSC).
    pub fn from_tuples(tuples: &SpTuples<IT, NT>) -> Self {
        if tuples.is_empty() {
            return SpDCCols::new(tuples.nrow(), tuples.ncol());
        }
        let dcsc = Dcsc::from_sorted_tuples(tuples.tuples());
        SpDCCols::from_dcsc(tuples.nrow(), tuples.ncol(), dcsc)
    }

    /// Create from SpTuples, transposing in the process.
    pub fn from_tuples_transposed(tuples: &SpTuples<IT, NT>) -> Self {
        if tuples.is_empty() {
            return SpDCCols::new(tuples.ncol(), tuples.nrow());
        }
        // Build transposed tuples (swap row/col), then sort by new column
        let mut trans_tuples: Vec<(IT, IT, NT)> = tuples
            .iter()
            .map(|&(r, c, v)| (c, r, v))
            .collect();
        trans_tuples.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let dcsc = Dcsc::from_sorted_tuples(&trans_tuples);
        SpDCCols::from_dcsc(tuples.ncol(), tuples.nrow(), dcsc)
    }

    /// Access the underlying DCSC structure.
    pub fn dcsc(&self) -> Option<&Dcsc<IT, NT>> {
        self.dcsc.as_ref()
    }

    /// Mutable access to the underlying DCSC structure.
    pub fn dcsc_mut(&mut self) -> Option<&mut Dcsc<IT, NT>> {
        self.dcsc.as_mut()
    }

    /// Convert to SpTuples.
    pub fn to_tuples(&self) -> SpTuples<IT, NT> {
        match &self.dcsc {
            Some(d) => SpTuples::from_tuples(self.m, self.n, d.to_tuples(), true),
            None => SpTuples::new(self.m, self.n),
        }
    }

    /// Number of nonempty columns.
    pub fn nzc(&self) -> usize {
        self.dcsc.as_ref().map_or(0, |d| d.nzc)
    }

    /// Compute load imbalance: max_nnz_per_column / avg_nnz_per_column.
    pub fn load_imbalance(&self) -> f64 {
        match &self.dcsc {
            None => 1.0,
            Some(d) => {
                if d.nzc == 0 {
                    return 1.0;
                }
                let avg = d.nz as f64 / d.nzc as f64;
                let max_col_nnz = (0..d.nzc)
                    .map(|i| d.cp[i + 1].as_usize() - d.cp[i].as_usize())
                    .max()
                    .unwrap_or(0) as f64;
                max_col_nnz / avg
            }
        }
    }

    /// Element-wise multiplication with another SpDCCols.
    pub fn ewise_mult<F: Fn(&NT, &NT) -> NT>(&self, other: &SpDCCols<IT, NT>, op: F) -> Self {
        match (&self.dcsc, &other.dcsc) {
            (Some(d1), Some(d2)) => {
                let result = d1.ewise_mult(d2, op);
                SpDCCols::from_dcsc(self.m, self.n, result)
            }
            _ => SpDCCols::new(self.m, self.n),
        }
    }

    /// Column iterator for traversing nonempty columns.
    pub fn col_iter(&self) -> SpDCColsColIter<'_, IT, NT> {
        SpDCColsColIter {
            inner: self.dcsc.as_ref().map(|d| d.col_iter()),
        }
    }
}

impl<IT: IndexType, NT: NumericType> SpMatTrait<IT, NT> for SpDCCols<IT, NT> {
    fn create(essentials: &[IT]) -> Self {
        assert!(essentials.len() >= 2);
        SpDCCols::new(essentials[0], essentials[1])
    }

    fn create_from_tuples(_size: IT, nrow: IT, ncol: IT, tuples: Vec<(IT, IT, NT)>) -> Self {
        let sp = SpTuples::from_tuples(nrow, ncol, tuples, false);
        SpDCCols::from_tuples(&sp)
    }

    fn nrow(&self) -> IT {
        self.m
    }

    fn ncol(&self) -> IT {
        self.n
    }

    fn nnz(&self) -> IT {
        self.nnz_count
    }

    fn transpose(&mut self) {
        std::mem::swap(&mut self.m, &mut self.n);
        if let Some(ref d) = self.dcsc {
            let tuples = d.to_tuples();
            let mut trans: Vec<(IT, IT, NT)> = tuples.into_iter().map(|(r, c, v)| (c, r, v)).collect();
            trans.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            self.dcsc = Some(Dcsc::from_sorted_tuples(&trans));
        }
    }

    fn apply<F: Fn(&NT) -> NT>(&mut self, op: F) {
        if let Some(ref mut d) = self.dcsc {
            d.apply(op);
        }
    }

    fn prune<F: Fn(&NT) -> bool>(&mut self, pred: F) {
        if let Some(ref mut d) = self.dcsc {
            d.prune(pred);
            self.nnz_count = IT::from_usize(d.nz);
            if d.nz == 0 {
                self.dcsc = None;
            }
        }
    }
}

/// Iterator over columns of a SpDCCols matrix.
pub struct SpDCColsColIter<'a, IT: IndexType, NT: NumericType> {
    inner: Option<crate::sparse::dcsc::DcscColIter<'a, IT, NT>>,
}

impl<'a, IT: IndexType, NT: NumericType> Iterator for SpDCColsColIter<'a, IT, NT> {
    type Item = crate::sparse::dcsc::DcscColumn<'a, IT, NT>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.as_mut()?.next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_tuples() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (1, 0, 2.0),
            (0, 2, 3.0),
        ];
        let sp = SpTuples::from_tuples(3, 3, tuples, false);
        let dc = SpDCCols::from_tuples(&sp);
        assert_eq!(dc.nrow(), 3);
        assert_eq!(dc.ncol(), 3);
        assert_eq!(dc.nnz(), 3);
        assert_eq!(dc.nzc(), 2);
    }

    #[test]
    fn test_transpose() {
        let tuples = vec![(0i64, 1i64, 5.0f64)];
        let sp = SpTuples::from_tuples(3, 4, tuples, false);
        let mut dc = SpDCCols::from_tuples(&sp);
        dc.transpose();
        assert_eq!(dc.nrow(), 4);
        assert_eq!(dc.ncol(), 3);
    }

    #[test]
    fn test_empty() {
        let dc: SpDCCols<i64, f64> = SpDCCols::new(5, 5);
        assert!(dc.is_zero());
        assert_eq!(dc.nzc(), 0);
    }

    #[test]
    fn test_roundtrip() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (1, 2, 2.0),
            (2, 1, 3.0),
        ];
        let sp = SpTuples::from_tuples(3, 3, tuples.clone(), false);
        let dc = SpDCCols::from_tuples(&sp);
        let recovered = dc.to_tuples();
        assert_eq!(recovered.len(), 3);
    }
}
