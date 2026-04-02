//! Connected Components using linear-algebraic primitives.
//!
//! Implements the Awerbuch-Shiloach style algorithm using
//! sparse matrix operations (star detection and hooking).

use crate::dist::fully_dist_vec::FullyDistVec;
use crate::dist::sp_par_mat::SpParMat;
use crate::traits::IndexType;

/// Compute connected components of an undirected graph.
///
/// Uses an iterative label-propagation approach:
/// 1. Initialize each vertex's component label to its own index
/// 2. Each iteration, propagate the minimum label along edges
/// 3. Repeat until no labels change
///
/// Returns a vector where `labels[v]` is the component ID (minimum vertex in component).
pub fn connected_components(adj: &SpParMat<i64, i64>) -> FullyDistVec<i64, i64> {
    let n = adj.nrow().as_usize();
    let mut labels = FullyDistVec::<i64, i64>::from_local((0..n as i64).collect());

    let mut changed = true;
    while changed {
        changed = false;

        // For each edge (i, j), propagate: labels[i] = min(labels[i], labels[j])
        if let Some(dcsc) = adj.local_mat().dcsc() {
            for col in dcsc.col_iter() {
                let j = col.col_id.as_usize();
                let label_j = labels.get_local(j);
                for (&row, _) in col.row_inds.iter().zip(col.values.iter()) {
                    let i = row.as_usize();
                    let label_i = labels.get_local(i);
                    if label_j < label_i {
                        labels.set_local(i, label_j);
                        changed = true;
                    }
                    // Also propagate in reverse direction
                    let label_i_new = labels.get_local(i);
                    if label_i_new < labels.get_local(j) {
                        labels.set_local(j, label_i_new);
                        changed = true;
                    }
                }
            }
        }

        // Pointer jumping: labels[i] = labels[labels[i]]
        let mut jumped = true;
        while jumped {
            jumped = false;
            for i in 0..n {
                let li = labels.get_local(i) as usize;
                if li < n {
                    let lli = labels.get_local(li);
                    if lli != labels.get_local(i) {
                        labels.set_local(i, lli);
                        jumped = true;
                    }
                }
            }
        }
    }

    labels
}

#[cfg(test)]
mod tests {
    // Connected components tests require MPI initialization
    // See integration tests for full testing
}
