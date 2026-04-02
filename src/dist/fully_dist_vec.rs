//! FullyDistVec: Dense vector distributed across all processes.
//!
//! Each process owns a contiguous segment of the global vector.
//! For a vector of length `n` across `p` processes, process `i` owns
//! elements `[i*n/p .. (i+1)*n/p)`.

use crate::dist::comm_grid::CommGrid;
use crate::traits::{IndexType, NumericType};

use std::sync::Arc;

/// A dense vector fully distributed across all MPI processes.
#[derive(Debug, Clone)]
pub struct FullyDistVec<IT: IndexType, NT: NumericType> {
    /// Local array of values owned by this process.
    arr: Vec<NT>,
    /// Global length of the vector.
    glen: IT,
    /// Communication grid.
    grid: Option<Arc<CommGrid>>,
}

impl<IT: IndexType, NT: NumericType> FullyDistVec<IT, NT> {
    /// Create an empty distributed vector.
    pub fn new() -> Self {
        FullyDistVec {
            arr: Vec::new(),
            glen: IT::zero(),
            grid: None,
        }
    }

    /// Create a distributed vector of given global length, initialized to a value.
    pub fn with_value(grid: Arc<CommGrid>, glen: IT, initval: NT) -> Self {
        let nprocs = grid.size() as usize;
        let rank = grid.rank() as usize;
        let total = glen.as_usize();
        let local_len = total / nprocs + if rank < total % nprocs { 1 } else { 0 };

        FullyDistVec {
            arr: vec![initval; local_len],
            glen,
            grid: Some(grid),
        }
    }

    /// Create from a local vector (without MPI - for single-process use or testing).
    pub fn from_local(arr: Vec<NT>) -> Self {
        let glen = IT::from_usize(arr.len());
        FullyDistVec {
            arr,
            glen,
            grid: None,
        }
    }

    /// Create from a local vector with a grid.
    pub fn from_local_with_grid(arr: Vec<NT>, glen: IT, grid: Arc<CommGrid>) -> Self {
        FullyDistVec {
            arr,
            glen,
            grid: Some(grid),
        }
    }

    /// Global length of the vector.
    pub fn len(&self) -> IT {
        self.glen
    }

    /// Whether the vector is empty.
    pub fn is_empty(&self) -> bool {
        self.glen == IT::zero()
    }

    /// Size of the local array on this process.
    pub fn local_len(&self) -> usize {
        self.arr.len()
    }

    /// Reference to the local array.
    pub fn local_arr(&self) -> &[NT] {
        &self.arr
    }

    /// Mutable reference to the local array.
    pub fn local_arr_mut(&mut self) -> &mut [NT] {
        &mut self.arr
    }

    /// Get the communication grid.
    pub fn grid(&self) -> Option<&Arc<CommGrid>> {
        self.grid.as_ref()
    }

    /// Set a local element by local index.
    pub fn set_local(&mut self, idx: usize, val: NT) {
        self.arr[idx] = val;
    }

    /// Get a local element by local index.
    pub fn get_local(&self, idx: usize) -> NT {
        self.arr[idx]
    }

    /// Map the global index to (owner_rank, local_index).
    pub fn owner_and_local(&self, global_idx: IT) -> (usize, usize) {
        let nprocs = self.grid.as_ref().map(|g| g.size() as usize).unwrap_or(1);
        let total = self.glen.as_usize();
        let gi = global_idx.as_usize();

        // Each process owns ceil(total/nprocs) or floor(total/nprocs) elements
        let base = total / nprocs;
        let remainder = total % nprocs;

        if gi < remainder * (base + 1) {
            (gi / (base + 1), gi % (base + 1))
        } else {
            let adjusted = gi - remainder * (base + 1);
            (remainder + adjusted / base, adjusted % base)
        }
    }

    /// Fill the vector with an iota sequence: first, first+1, first+2, ...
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

        self.arr.resize(local_len, NT::default());
        for i in 0..local_len {
            self.arr[i] = first + NT::from(local_start + i);
        }
    }

    /// Apply a unary operation to all local elements.
    pub fn apply<F: Fn(&NT) -> NT>(&mut self, op: F) {
        for v in &mut self.arr {
            *v = op(v);
        }
    }

    /// Apply a binary operation with index: op(value, global_index).
    pub fn apply_ind<F: Fn(&NT, IT) -> NT>(&mut self, op: F) {
        let nprocs = self.grid.as_ref().map(|g| g.size() as usize).unwrap_or(1);
        let rank = self.grid.as_ref().map(|g| g.rank() as usize).unwrap_or(0);
        let total = self.glen.as_usize();
        let local_start = rank * total / nprocs;

        for (i, v) in self.arr.iter_mut().enumerate() {
            *v = op(v, IT::from_usize(local_start + i));
        }
    }

    /// Count elements satisfying a predicate.
    pub fn count<F: Fn(&NT) -> bool>(&self, pred: F) -> IT {
        IT::from_usize(self.arr.iter().filter(|v| pred(v)).count())
    }

    /// Find indices where predicate holds (returns local indices).
    pub fn find_inds<F: Fn(&NT) -> bool>(&self, pred: F) -> Vec<IT> {
        let nprocs = self.grid.as_ref().map(|g| g.size() as usize).unwrap_or(1);
        let rank = self.grid.as_ref().map(|g| g.rank() as usize).unwrap_or(0);
        let total = self.glen.as_usize();
        let local_start = rank * total / nprocs;

        self.arr
            .iter()
            .enumerate()
            .filter(|(_, v)| pred(v))
            .map(|(i, _)| IT::from_usize(local_start + i))
            .collect()
    }

    /// Element-wise addition with another vector.
    pub fn add_assign(&mut self, other: &FullyDistVec<IT, NT>)
    where
        NT: std::ops::Add<Output = NT>,
    {
        assert_eq!(self.arr.len(), other.arr.len());
        for (a, b) in self.arr.iter_mut().zip(other.arr.iter()) {
            *a = *a + *b;
        }
    }

    /// Element-wise subtraction.
    pub fn sub_assign(&mut self, other: &FullyDistVec<IT, NT>)
    where
        NT: std::ops::Sub<Output = NT>,
    {
        assert_eq!(self.arr.len(), other.arr.len());
        for (a, b) in self.arr.iter_mut().zip(other.arr.iter()) {
            *a = *a - *b;
        }
    }

    /// Reduce all elements with a binary operation.
    pub fn reduce<F: Fn(NT, NT) -> NT>(&self, op: F, identity: NT) -> NT {
        self.arr.iter().fold(identity, |acc, v| op(acc, *v))
    }
}

impl<IT: IndexType, NT: NumericType + PartialEq> PartialEq for FullyDistVec<IT, NT> {
    fn eq(&self, other: &Self) -> bool {
        self.glen == other.glen && self.arr == other.arr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_local() {
        let v = FullyDistVec::<i64, f64>::from_local(vec![1.0, 2.0, 3.0]);
        assert_eq!(v.len(), 3);
        assert_eq!(v.local_len(), 3);
        assert_eq!(v.get_local(1), 2.0);
    }

    #[test]
    fn test_apply() {
        let mut v = FullyDistVec::<i64, f64>::from_local(vec![1.0, 2.0, 3.0]);
        v.apply(|x| x * 2.0);
        assert_eq!(v.local_arr(), &[2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_count() {
        let v = FullyDistVec::<i64, f64>::from_local(vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(v.count(|x| *x > 2.0), 2);
    }

    #[test]
    fn test_reduce() {
        let v = FullyDistVec::<i64, f64>::from_local(vec![1.0, 2.0, 3.0]);
        let sum = v.reduce(|a, b| a + b, 0.0);
        assert_eq!(sum, 6.0);
    }

    #[test]
    fn test_add_assign() {
        let mut v1 = FullyDistVec::<i64, f64>::from_local(vec![1.0, 2.0]);
        let v2 = FullyDistVec::<i64, f64>::from_local(vec![3.0, 4.0]);
        v1.add_assign(&v2);
        assert_eq!(v1.local_arr(), &[4.0, 6.0]);
    }
}
