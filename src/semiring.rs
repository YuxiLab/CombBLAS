//! Semiring definitions for generalized sparse matrix operations.
//!
//! Semirings decouple the algebraic operations from the data structures,
//! enabling the same SpGEMM/SpMV code to implement BFS, shortest paths,
//! connected components, etc. by simply swapping the semiring.

use crate::traits::NumericType;
use std::cmp;

/// A semiring defines `add`, `multiply`, and an additive identity.
///
/// The type parameters are simplified compared to C++ CombBLAS:
/// input and output are the same type T.
pub trait Semiring<T: NumericType> {
    /// Additive identity element.
    fn id() -> T;

    /// Addition operation (associative, commutative, with identity `id()`).
    fn add(a: &T, b: &T) -> T;

    /// Multiplication operation (distributes over addition).
    fn multiply(a: &T, b: &T) -> T;

    /// Fused multiply-add: y = add(y, multiply(a, x)).
    fn axpy(a: &T, x: &T, y: &mut T) {
        *y = Self::add(y, &Self::multiply(a, x));
    }
}

/// Standard (+, ×) semiring for f64.
pub struct PlusTimesSRing;

impl Semiring<f64> for PlusTimesSRing {
    fn id() -> f64 { 0.0 }
    fn add(a: &f64, b: &f64) -> f64 { a + b }
    fn multiply(a: &f64, b: &f64) -> f64 { a * b }
}

impl Semiring<i64> for PlusTimesSRing {
    fn id() -> i64 { 0 }
    fn add(a: &i64, b: &i64) -> i64 { a + b }
    fn multiply(a: &i64, b: &i64) -> i64 { a * b }
}

impl Semiring<i32> for PlusTimesSRing {
    fn id() -> i32 { 0 }
    fn add(a: &i32, b: &i32) -> i32 { a + b }
    fn multiply(a: &i32, b: &i32) -> i32 { a * b }
}

/// Min-plus (tropical) semiring for shortest-path computations.
pub struct MinPlusSRing;

impl Semiring<f64> for MinPlusSRing {
    fn id() -> f64 { f64::INFINITY }

    fn add(a: &f64, b: &f64) -> f64 { a.min(*b) }

    fn multiply(a: &f64, b: &f64) -> f64 {
        if *a == f64::INFINITY || *b == f64::INFINITY {
            f64::INFINITY
        } else {
            a + b
        }
    }
}

/// Select2nd semiring: multiply returns second operand.
pub struct Select2ndSRing;

impl<T: NumericType> Semiring<T> for Select2ndSRing {
    fn id() -> T { T::zero() }
    fn add(_a: &T, b: &T) -> T { *b }
    fn multiply(_a: &T, b: &T) -> T { *b }
}

/// Select1st semiring: multiply returns first operand.
pub struct Select1stSRing;

impl<T: NumericType> Semiring<T> for Select1stSRing {
    fn id() -> T { T::zero() }
    fn add(a: &T, _b: &T) -> T { *a }
    fn multiply(a: &T, _b: &T) -> T { *a }
}

/// Max-select semiring for BFS parent tracking.
pub struct SelectMaxSRing;

impl Semiring<i64> for SelectMaxSRing {
    fn id() -> i64 { i64::MIN }
    fn add(a: &i64, b: &i64) -> i64 { *cmp::max(a, b) }
    fn multiply(_a: &i64, b: &i64) -> i64 { *b }
}

// Common unary and binary operations (corresponding to Operations.h)

pub fn identity<T: Copy>(x: &T) -> T { *x }

pub fn safe_mult_inv(x: &f64) -> f64 {
    if *x == 0.0 { 0.0 } else { 1.0 / x }
}

pub fn set_value<T: Copy>(val: T) -> impl Fn(&T) -> T {
    move |_| val
}

pub fn sel2nd<T: Copy>(_a: &T, b: &T) -> T { *b }

pub fn maximum<T: Copy + PartialOrd>(a: &T, b: &T) -> T {
    if a >= b { *a } else { *b }
}

pub fn minimum<T: Copy + PartialOrd>(a: &T, b: &T) -> T {
    if a <= b { *a } else { *b }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plus_times_f64() {
        assert_eq!(<PlusTimesSRing as Semiring<f64>>::id(), 0.0);
        assert_eq!(<PlusTimesSRing as Semiring<f64>>::add(&3.0, &4.0), 7.0);
        assert_eq!(<PlusTimesSRing as Semiring<f64>>::multiply(&3.0, &4.0), 12.0);
    }

    #[test]
    fn test_min_plus() {
        assert_eq!(<MinPlusSRing as Semiring<f64>>::id(), f64::INFINITY);
        assert_eq!(<MinPlusSRing as Semiring<f64>>::add(&3.0, &5.0), 3.0);
        assert_eq!(<MinPlusSRing as Semiring<f64>>::multiply(&3.0, &5.0), 8.0);
        assert_eq!(<MinPlusSRing as Semiring<f64>>::multiply(&f64::INFINITY, &5.0), f64::INFINITY);
    }

    #[test]
    fn test_plus_times_i64() {
        assert_eq!(<PlusTimesSRing as Semiring<i64>>::id(), 0);
        assert_eq!(<PlusTimesSRing as Semiring<i64>>::add(&3, &4), 7);
        assert_eq!(<PlusTimesSRing as Semiring<i64>>::multiply(&3, &4), 12);
    }
}
