//! Graph algorithms built on sparse linear algebra primitives.

mod bfs;
mod cc;

pub use bfs::{bfs_top_down, bfs_direction_optimizing};
pub use cc::connected_components;
