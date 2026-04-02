//! Core traits for sparse matrix operations.

use num_traits::{One, Zero};
use std::fmt::Debug;
use std::ops::{Add, Mul};

/// Marker trait for index types used in sparse matrices.
pub trait IndexType:
    Copy
    + Clone
    + Debug
    + Default
    + PartialEq
    + Eq
    + PartialOrd
    + Ord
    + Send
    + Sync
    + Zero
    + One
    + Add<Output = Self>
    + Mul<Output = Self>
    + TryFrom<usize>
    + 'static
{
    fn as_usize(self) -> usize;
    fn from_usize(v: usize) -> Self;
}

impl IndexType for i32 {
    fn as_usize(self) -> usize { self as usize }
    fn from_usize(v: usize) -> Self { v as i32 }
}

impl IndexType for i64 {
    fn as_usize(self) -> usize { self as usize }
    fn from_usize(v: usize) -> Self { v as i64 }
}

impl IndexType for u64 {
    fn as_usize(self) -> usize { self as usize }
    fn from_usize(v: usize) -> Self { v as u64 }
}

impl IndexType for usize {
    fn as_usize(self) -> usize { self }
    fn from_usize(v: usize) -> Self { v }
}

/// Marker trait for numerical value types stored in sparse matrices.
pub trait NumericType:
    Copy + Clone + Debug + Default + PartialEq + Send + Sync + Add<Output = Self> + Mul<Output = Self> + Zero + One + 'static
{
}

impl NumericType for f32 {}
impl NumericType for f64 {}
impl NumericType for i32 {}
impl NumericType for i64 {}
impl NumericType for u32 {}
impl NumericType for u64 {}
impl NumericType for usize {}

/// Core trait for sequential sparse matrix types.
pub trait SpMatTrait<IT: IndexType, NT: NumericType>: Sized {
    fn create(essentials: &[IT]) -> Self;
    fn create_from_tuples(size: IT, nrow: IT, ncol: IT, tuples: Vec<(IT, IT, NT)>) -> Self;
    fn nrow(&self) -> IT;
    fn ncol(&self) -> IT;
    fn nnz(&self) -> IT;
    fn is_zero(&self) -> bool { self.nnz() == IT::zero() }
    fn transpose(&mut self);
    fn apply<F: Fn(&NT) -> NT>(&mut self, op: F);
    fn prune<F: Fn(&NT) -> bool>(&mut self, pred: F);
}
