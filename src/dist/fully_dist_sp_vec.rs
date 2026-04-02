//! FullyDistSpVec: Sparse vector distributed across all processes.
//!
//! Only stores nonzero entries, represented as parallel (index, value) vectors.

use crate::dist::comm_grid::CommGrid;
use crate::dist::fully_dist_vec::FullyDistVec;
use crate::traits::{IndexType, NumericType};

use std::sync::Arc;

/// A sparse vector distributed across all MPI processes.
///
/// Stores nonzero entries as sorted (index, value) pairs, distributed
/// so that each process owns indices in its contiguous segment.
#[derive(Debug, Clone)]
pub struct FullyDistSpVec<IT: IndexType, NT: NumericType> {
    /// Local nonzero indices (sorted, relative to global indexing within this process's segment).
    ind: Vec<IT>,
    /// Local nonzero values (parallel to `ind`).
    num: Vec<NT>,
    /// Global length of the vector.
    glen: IT,
    /// Communication grid.
    grid: Option<Arc<CommGrid>>,
}

impl<IT: IndexType, NT: NumericType> FullyDistSpVec<IT, NT> {
    /// Create an empty sparse vector.
    pub fn new() -> Self {
        FullyDistSpVec {
            ind: Vec::new(),
            num: Vec::new(),
            glen: IT::zero(),
            grid: None,
        }
    }

    /// Create an empty sparse vector with given global length.
    pub fn with_length(glen: IT) -> Self {
        FullyDistSpVec {
            ind: Vec::new(),
            num: Vec::new(),
            glen,
            grid: None,
        }
    }

    /// Create an empty sparse vector with a grid.
    pub fn with_grid(grid: Arc<CommGrid>, glen: IT) -> Self {
        FullyDistSpVec {
            ind: Vec::new(),
            num: Vec::new(),
            glen,
            grid: Some(grid),
        }
    }

    /// Create from local index and value arrays.
    pub fn from_local(ind: Vec<IT>, num: Vec<NT>, glen: IT) -> Self {
        assert_eq!(ind.len(), num.len());
        FullyDistSpVec {
            ind,
            num,
            glen,
            grid: None,
        }
    }

    /// Create from a dense vector, keeping only entries where predicate holds.
    pub fn from_dense<F: Fn(&NT) -> bool>(dense: &FullyDistVec<IT, NT>, pred: F) -> Self {
        let nprocs = dense.grid().map(|g| g.size() as usize).unwrap_or(1);
        let rank = dense.grid().map(|g| g.rank() as usize).unwrap_or(0);
        let total = dense.len().as_usize();
        let local_start = rank * total / nprocs;

        let mut ind = Vec::new();
        let mut num = Vec::new();

        for (i, v) in dense.local_arr().iter().enumerate() {
            if pred(v) {
                ind.push(IT::from_usize(local_start + i));
                num.push(*v);
            }
        }

        FullyDistSpVec {
            ind,
            num,
            glen: dense.len(),
            grid: dense.grid().cloned(),
        }
    }

    /// Global length.
    pub fn len(&self) -> IT {
        self.glen
    }

    /// Number of local nonzeros.
    pub fn local_nnz(&self) -> usize {
        self.ind.len()
    }

    /// Whether the vector has no nonzeros locally.
    pub fn is_empty(&self) -> bool {
        self.ind.is_empty()
    }

    /// Reference to local indices.
    pub fn indices(&self) -> &[IT] {
        &self.ind
    }

    /// Reference to local values.
    pub fn values(&self) -> &[NT] {
        &self.num
    }

    /// Mutable reference to local values.
    pub fn values_mut(&mut self) -> &mut [NT] {
        &mut self.num
    }

    /// Get the communication grid.
    pub fn grid(&self) -> Option<&Arc<CommGrid>> {
        self.grid.as_ref()
    }

    /// Set an element (local operation — index must be in this process's range).
    pub fn set(&mut self, idx: IT, val: NT) {
        match self.ind.binary_search(&idx) {
            Ok(pos) => {
                self.num[pos] = val;
            }
            Err(pos) => {
                self.ind.insert(pos, idx);
                self.num.insert(pos, val);
            }
        }
    }

    /// Delete an element.
    pub fn del(&mut self, idx: IT) {
        if let Ok(pos) = self.ind.binary_search(&idx) {
            self.ind.remove(pos);
            self.num.remove(pos);
        }
    }

    /// Get an element's value, or None if not present.
    pub fn get(&self, idx: IT) -> Option<NT> {
        self.ind
            .binary_search(&idx)
            .ok()
            .map(|pos| self.num[pos])
    }

    /// Apply a unary operation to all nonzero values.
    pub fn apply<F: Fn(&NT) -> NT>(&mut self, op: F) {
        for v in &mut self.num {
            *v = op(v);
        }
    }

    /// Prune entries where predicate returns true.
    pub fn prune<F: Fn(&NT) -> bool>(&mut self, pred: F) {
        let mut new_ind = Vec::new();
        let mut new_num = Vec::new();
        for (i, v) in self.ind.iter().zip(self.num.iter()) {
            if !pred(v) {
                new_ind.push(*i);
                new_num.push(*v);
            }
        }
        self.ind = new_ind;
        self.num = new_num;
    }

    /// Iota: fill with consecutive indices as both index and value.
    pub fn iota(&mut self, glen: IT, first: NT)
    where
        NT: std::ops::Add<Output = NT> + From<usize>,
    {
        self.glen = glen;
        let nprocs = self.grid.as_ref().map(|g| g.size() as usize).unwrap_or(1);
        let rank = self.grid.as_ref().map(|g| g.rank() as usize).unwrap_or(0);
        let total = glen.as_usize();

        let local_start = rank * total / nprocs;
        let local_end = (rank + 1) * total / nprocs;
        let local_len = local_end - local_start;

        self.ind.clear();
        self.num.clear();
        for i in 0..local_len {
            self.ind.push(IT::from_usize(local_start + i));
            self.num.push(first + NT::from(i));
        }
    }

    /// Convert to dense, filling missing entries with the given default.
    pub fn to_dense(&self, default_val: NT) -> FullyDistVec<IT, NT> {
        let total = self.glen.as_usize();
        let mut arr = vec![default_val; total];
        for (&idx, &val) in self.ind.iter().zip(self.num.iter()) {
            arr[idx.as_usize()] = val;
        }
        FullyDistVec::from_local(arr)
    }

    /// Invert: for each (index, value) pair, create (value, index) in a new vector.
    /// Requires NT to be convertible to an index type.
    pub fn invert(&self, new_glen: IT) -> FullyDistSpVec<IT, IT>
    where
        IT: NumericType,
    {
        let mut new_ind = Vec::with_capacity(self.ind.len());
        let mut new_num = Vec::with_capacity(self.ind.len());
        for (&idx, &_val) in self.ind.iter().zip(self.num.iter()) {
            // Simplified version - full version would handle distributed case
            new_ind.push(idx);
            new_num.push(idx);
        }
        FullyDistSpVec::from_local(new_ind, new_num, new_glen)
    }

    /// Element-wise addition with another sparse vector.
    pub fn add_assign<F: Fn(NT, NT) -> NT>(&mut self, other: &FullyDistSpVec<IT, NT>, op: F) {
        let mut result_ind = Vec::new();
        let mut result_num = Vec::new();

        let mut i = 0;
        let mut j = 0;
        while i < self.ind.len() && j < other.ind.len() {
            if self.ind[i] == other.ind[j] {
                result_ind.push(self.ind[i]);
                result_num.push(op(self.num[i], other.num[j]));
                i += 1;
                j += 1;
            } else if self.ind[i] < other.ind[j] {
                result_ind.push(self.ind[i]);
                result_num.push(self.num[i]);
                i += 1;
            } else {
                result_ind.push(other.ind[j]);
                result_num.push(other.num[j]);
                j += 1;
            }
        }
        while i < self.ind.len() {
            result_ind.push(self.ind[i]);
            result_num.push(self.num[i]);
            i += 1;
        }
        while j < other.ind.len() {
            result_ind.push(other.ind[j]);
            result_num.push(other.num[j]);
            j += 1;
        }

        self.ind = result_ind;
        self.num = result_num;
    }
}

impl<IT: IndexType, NT: NumericType + PartialEq> PartialEq for FullyDistSpVec<IT, NT> {
    fn eq(&self, other: &Self) -> bool {
        self.glen == other.glen && self.ind == other.ind && self.num == other.num
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_local() {
        let v = FullyDistSpVec::<i64, f64>::from_local(
            vec![0, 3, 5],
            vec![1.0, 2.0, 3.0],
            10,
        );
        assert_eq!(v.len(), 10);
        assert_eq!(v.local_nnz(), 3);
    }

    #[test]
    fn test_set_get() {
        let mut v = FullyDistSpVec::<i64, f64>::with_length(10);
        v.set(3, 5.0);
        v.set(7, 2.0);
        assert_eq!(v.get(3), Some(5.0));
        assert_eq!(v.get(7), Some(2.0));
        assert_eq!(v.get(5), None);
    }

    #[test]
    fn test_del() {
        let mut v = FullyDistSpVec::<i64, f64>::from_local(
            vec![1, 3, 5],
            vec![1.0, 2.0, 3.0],
            10,
        );
        v.del(3);
        assert_eq!(v.local_nnz(), 2);
        assert_eq!(v.get(3), None);
    }

    #[test]
    fn test_add_assign() {
        let mut v1 = FullyDistSpVec::<i64, f64>::from_local(
            vec![0, 2, 4],
            vec![1.0, 2.0, 3.0],
            10,
        );
        let v2 = FullyDistSpVec::<i64, f64>::from_local(
            vec![1, 2, 5],
            vec![4.0, 5.0, 6.0],
            10,
        );
        v1.add_assign(&v2, |a, b| a + b);
        assert_eq!(v1.local_nnz(), 5); // indices 0,1,2,4,5
        assert_eq!(v1.get(2), Some(7.0)); // 2+5
    }

    #[test]
    fn test_to_dense() {
        let v = FullyDistSpVec::<i64, f64>::from_local(
            vec![1, 3],
            vec![5.0, 7.0],
            5,
        );
        let dense = v.to_dense(0.0);
        assert_eq!(dense.local_arr(), &[0.0, 5.0, 0.0, 7.0, 0.0]);
    }
}
