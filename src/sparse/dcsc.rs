//! Dcsc: Double Compressed Sparse Columns (DCSC) — the hypersparse format.
//!
//! In standard CSC, a column pointer array of length ncol+1 is needed even if
//! most columns are empty. DCSC only stores columns that contain nonzeros,
//! making it efficient for hypersparse matrices (nnz << ncol).
//!
//! Layout:
//!   jc[0..nzc]          — column indices of nonempty columns
//!   cp[0..nzc+1]        — column pointers into ir/values
//!   ir[0..nz]           — row indices
//!   values[0..nz]       — numerical values

use crate::traits::{IndexType, NumericType};

/// Double Compressed Sparse Columns storage.
#[derive(Debug, Clone)]
pub struct Dcsc<IT: IndexType, NT: NumericType> {
    /// Column indices of nonempty columns, length `nzc`.
    pub jc: Vec<IT>,
    /// Column pointers, length `nzc + 1`.
    pub cp: Vec<IT>,
    /// Row indices, length `nz`.
    pub ir: Vec<IT>,
    /// Numerical values, length `nz`.
    pub values: Vec<NT>,
    /// Number of nonzeros.
    pub nz: usize,
    /// Number of nonempty columns.
    pub nzc: usize,
}

impl<IT: IndexType, NT: NumericType> Dcsc<IT, NT> {
    /// Create an empty DCSC structure.
    pub fn new() -> Self {
        Dcsc {
            jc: Vec::new(),
            cp: vec![IT::zero()],
            ir: Vec::new(),
            values: Vec::new(),
            nz: 0,
            nzc: 0,
        }
    }

    /// Create with pre-allocated capacity.
    pub fn with_capacity(nz: usize, nzc: usize) -> Self {
        let mut cp = Vec::with_capacity(nzc + 1);
        cp.push(IT::zero());
        Dcsc {
            jc: Vec::with_capacity(nzc),
            cp,
            ir: Vec::with_capacity(nz),
            values: Vec::with_capacity(nz),
            nz: 0,
            nzc: 0,
        }
    }

    /// Build DCSC from sorted (row, col, value) tuples.
    pub fn from_sorted_tuples(tuples: &[(IT, IT, NT)]) -> Self {
        if tuples.is_empty() {
            return Dcsc::new();
        }

        let nz = tuples.len();
        let mut jc = Vec::new();
        let mut cp = Vec::new();
        let mut ir = Vec::with_capacity(nz);
        let mut values = Vec::with_capacity(nz);

        let mut prev_col: Option<IT> = None;
        for (i, &(r, c, v)) in tuples.iter().enumerate() {
            if prev_col.is_none() || prev_col.unwrap() != c {
                jc.push(c);
                cp.push(IT::from_usize(i));
                prev_col = Some(c);
            }
            ir.push(r);
            values.push(v);
        }
        cp.push(IT::from_usize(nz));

        let nzc = jc.len();
        Dcsc {
            jc,
            cp,
            ir,
            values,
            nz,
            nzc,
        }
    }

    /// Build from CSC arrays, skipping empty columns to produce DCSC.
    pub fn from_csc(
        ncol: usize,
        col_ptrs: &[IT],
        row_inds: &[IT],
        vals: &[NT],
    ) -> Self {
        let mut jc = Vec::new();
        let mut cp = Vec::new();
        let mut ir = Vec::new();
        let mut values = Vec::new();

        let mut offset = IT::zero();
        for j in 0..ncol {
            let start = col_ptrs[j].as_usize();
            let end = col_ptrs[j + 1].as_usize();
            if start < end {
                jc.push(IT::from_usize(j));
                cp.push(offset);
                for idx in start..end {
                    ir.push(row_inds[idx]);
                    values.push(vals[idx]);
                    offset = offset + IT::one();
                }
            }
        }
        cp.push(offset);

        let nz = ir.len();
        let nzc = jc.len();
        Dcsc {
            jc,
            cp,
            ir,
            values,
            nz,
            nzc,
        }
    }

    /// Iterate over nonempty columns.
    pub fn col_iter(&self) -> DcscColIter<'_, IT, NT> {
        DcscColIter { dcsc: self, pos: 0 }
    }

    /// Get a specific column by its index in jc (not the column number).
    pub fn col_at(&self, idx: usize) -> DcscColumn<'_, IT, NT> {
        let start = self.cp[idx].as_usize();
        let end = self.cp[idx + 1].as_usize();
        DcscColumn {
            col_id: self.jc[idx],
            row_inds: &self.ir[start..end],
            values: &self.values[start..end],
        }
    }

    /// Find column `col` and return its index in jc, or None.
    pub fn find_col(&self, col: IT) -> Option<usize> {
        self.jc.binary_search(&col).ok()
    }

    /// Apply a unary operation to all values.
    pub fn apply<F: Fn(&NT) -> NT>(&mut self, op: F) {
        for v in &mut self.values {
            *v = op(v);
        }
    }

    /// Prune entries where predicate returns true.
    pub fn prune<F: Fn(&NT) -> bool>(&mut self, pred: F) {
        let mut new_jc = Vec::new();
        let mut new_cp = Vec::new();
        let mut new_ir = Vec::new();
        let mut new_values = Vec::new();

        for c in 0..self.nzc {
            let start = self.cp[c].as_usize();
            let end = self.cp[c + 1].as_usize();
            let col_start = new_ir.len();
            for idx in start..end {
                if !pred(&self.values[idx]) {
                    new_ir.push(self.ir[idx]);
                    new_values.push(self.values[idx]);
                }
            }
            if new_ir.len() > col_start {
                new_jc.push(self.jc[c]);
                new_cp.push(IT::from_usize(col_start));
            }
        }
        new_cp.push(IT::from_usize(new_ir.len()));

        self.nz = new_ir.len();
        self.nzc = new_jc.len();
        self.jc = new_jc;
        self.cp = new_cp;
        self.ir = new_ir;
        self.values = new_values;
    }

    /// Element-wise multiply with another DCSC (intersection of nonzero patterns).
    pub fn ewise_mult<F: Fn(&NT, &NT) -> NT>(&self, other: &Dcsc<IT, NT>, op: F) -> Dcsc<IT, NT> {
        let mut result = Dcsc::with_capacity(
            std::cmp::min(self.nz, other.nz),
            std::cmp::min(self.nzc, other.nzc),
        );

        let mut i = 0usize;
        let mut j = 0usize;

        while i < self.nzc && j < other.nzc {
            if self.jc[i] == other.jc[j] {
                let col = self.jc[i];
                let s1 = self.cp[i].as_usize();
                let e1 = self.cp[i + 1].as_usize();
                let s2 = other.cp[j].as_usize();
                let e2 = other.cp[j + 1].as_usize();

                let col_start = result.ir.len();
                let mut p1 = s1;
                let mut p2 = s2;
                while p1 < e1 && p2 < e2 {
                    if self.ir[p1] == other.ir[p2] {
                        result.ir.push(self.ir[p1]);
                        result.values.push(op(&self.values[p1], &other.values[p2]));
                        p1 += 1;
                        p2 += 1;
                    } else if self.ir[p1] < other.ir[p2] {
                        p1 += 1;
                    } else {
                        p2 += 1;
                    }
                }

                if result.ir.len() > col_start {
                    result.jc.push(col);
                    result.cp.push(IT::from_usize(col_start));
                }

                i += 1;
                j += 1;
            } else if self.jc[i] < other.jc[j] {
                i += 1;
            } else {
                j += 1;
            }
        }

        result.cp.push(IT::from_usize(result.ir.len()));
        result.nz = result.ir.len();
        result.nzc = result.jc.len();
        result
    }

    /// Resize internal storage.
    pub fn resize(&mut self, new_nzc: usize, new_nz: usize) {
        self.jc.resize(new_nzc, IT::zero());
        self.cp.resize(new_nzc + 1, IT::zero());
        self.ir.resize(new_nz, IT::zero());
        self.values.resize(new_nz, NT::default());
        self.nzc = new_nzc;
        self.nz = new_nz;
    }

    /// Convert to tuples (row, col, value).
    pub fn to_tuples(&self) -> Vec<(IT, IT, NT)> {
        let mut tuples = Vec::with_capacity(self.nz);
        for c in 0..self.nzc {
            let col = self.jc[c];
            let start = self.cp[c].as_usize();
            let end = self.cp[c + 1].as_usize();
            for idx in start..end {
                tuples.push((self.ir[idx], col, self.values[idx]));
            }
        }
        tuples
    }
}

/// A view into a single column of a DCSC matrix.
#[derive(Debug)]
pub struct DcscColumn<'a, IT: IndexType, NT: NumericType> {
    pub col_id: IT,
    pub row_inds: &'a [IT],
    pub values: &'a [NT],
}

impl<'a, IT: IndexType, NT: NumericType> DcscColumn<'a, IT, NT> {
    pub fn nnz(&self) -> usize {
        self.row_inds.len()
    }
}

/// Iterator over nonempty columns of a DCSC matrix.
pub struct DcscColIter<'a, IT: IndexType, NT: NumericType> {
    dcsc: &'a Dcsc<IT, NT>,
    pos: usize,
}

impl<'a, IT: IndexType, NT: NumericType> Iterator for DcscColIter<'a, IT, NT> {
    type Item = DcscColumn<'a, IT, NT>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.dcsc.nzc {
            return None;
        }
        let col = self.dcsc.col_at(self.pos);
        self.pos += 1;
        Some(col)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_sorted_tuples() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (2, 0, 2.0),
            (1, 3, 3.0),
            (0, 5, 4.0),
        ];
        let dcsc = Dcsc::from_sorted_tuples(&tuples);
        assert_eq!(dcsc.nz, 4);
        assert_eq!(dcsc.nzc, 3); // columns 0, 3, 5
        assert_eq!(dcsc.jc, vec![0, 3, 5]);
    }

    #[test]
    fn test_col_iter() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (1, 0, 2.0),
            (0, 2, 3.0),
        ];
        let dcsc = Dcsc::from_sorted_tuples(&tuples);
        let cols: Vec<_> = dcsc.col_iter().collect();
        assert_eq!(cols.len(), 2);
        assert_eq!(cols[0].col_id, 0);
        assert_eq!(cols[0].nnz(), 2);
        assert_eq!(cols[1].col_id, 2);
        assert_eq!(cols[1].nnz(), 1);
    }

    #[test]
    fn test_ewise_mult() {
        let tuples1 = vec![
            (0i64, 0i64, 2.0f64),
            (1, 0, 3.0),
            (0, 1, 4.0),
        ];
        let tuples2 = vec![
            (0i64, 0i64, 5.0f64),
            (0, 1, 6.0),
            (1, 1, 7.0),
        ];
        let d1 = Dcsc::from_sorted_tuples(&tuples1);
        let d2 = Dcsc::from_sorted_tuples(&tuples2);
        let result = d1.ewise_mult(&d2, |a, b| a * b);
        // Intersection: (0,0) and (0,1)
        assert_eq!(result.nz, 2);
        assert_eq!(result.values[0], 10.0); // 2*5
        assert_eq!(result.values[1], 24.0); // 4*6
    }

    #[test]
    fn test_to_tuples() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (1, 0, 2.0),
            (0, 2, 3.0),
        ];
        let dcsc = Dcsc::from_sorted_tuples(&tuples);
        let recovered = dcsc.to_tuples();
        assert_eq!(recovered, tuples);
    }
}
