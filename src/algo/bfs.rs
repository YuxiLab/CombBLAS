//! Breadth-First Search algorithms using sparse matrix-vector multiplication.
//!
//! BFS is implemented as iterated SpMSpV (sparse matrix × sparse vector)
//! using appropriate semirings.

use crate::dist::fully_dist_sp_vec::FullyDistSpVec;
use crate::dist::fully_dist_vec::FullyDistVec;
use crate::dist::sp_par_mat::{spmv_sparse, SpParMat};
use crate::semiring::Semiring;
use crate::traits::IndexType;

/// BFS semiring: multiply selects the parent, add picks any valid parent.
pub struct BfsSRing;

impl Semiring<i64> for BfsSRing {
    fn id() -> i64 { -1 }

    fn add(a: &i64, b: &i64) -> i64 {
        if *a == -1 { *b } else { *a }
    }

    fn multiply(_edge: &i64, parent: &i64) -> i64 {
        *parent
    }
}

/// Top-down BFS from a source vertex.
///
/// Returns a parent vector where `parents[v]` is the parent of `v` in the BFS tree,
/// or -1 if `v` is unreachable.
pub fn bfs_top_down(
    adj: &SpParMat<i64, i64>,
    source: i64,
) -> FullyDistVec<i64, i64> {
    let n = adj.nrow().as_usize();
    let mut parents = FullyDistVec::<i64, i64>::from_local(vec![-1i64; n]);
    parents.set_local(source as usize, source);

    let mut frontier = FullyDistSpVec::<i64, i64>::from_local(
        vec![source],
        vec![source],
        adj.nrow(),
    );

    while frontier.local_nnz() > 0 {
        let candidates = spmv_sparse::<i64, i64, BfsSRing>(adj, &frontier);

        let mut new_ind = Vec::new();
        let mut new_num = Vec::new();
        for (&idx, &val) in candidates.indices().iter().zip(candidates.values().iter()) {
            let i = idx.as_usize();
            if i < parents.local_len() && parents.get_local(i) == -1 {
                new_ind.push(idx);
                new_num.push(val);
                parents.set_local(i, val);
            }
        }

        frontier = FullyDistSpVec::from_local(new_ind, new_num, adj.nrow());
    }

    parents
}

/// Direction-optimizing BFS (switches between top-down and bottom-up).
pub fn bfs_direction_optimizing(
    adj: &SpParMat<i64, i64>,
    source: i64,
    alpha: f64,
    beta: f64,
) -> FullyDistVec<i64, i64> {
    let n = adj.nrow().as_usize();
    let total_edges = adj.nnz().as_usize();
    let mut parents = FullyDistVec::<i64, i64>::from_local(vec![-1i64; n]);
    parents.set_local(source as usize, source);

    let mut frontier = FullyDistSpVec::<i64, i64>::from_local(
        vec![source],
        vec![source],
        adj.nrow(),
    );

    let mut visited_count = 1usize;
    let mut use_top_down = true;

    while frontier.local_nnz() > 0 {
        let frontier_size = frontier.local_nnz();
        let frontier_edges_est = frontier_size * (total_edges / n.max(1));
        let remaining_edges = total_edges.saturating_sub(visited_count * total_edges / n.max(1));

        if use_top_down && frontier_edges_est as f64 > remaining_edges as f64 / alpha {
            use_top_down = false;
        }
        if !use_top_down && (frontier_size as f64) <= n as f64 / beta {
            use_top_down = true;
        }

        if use_top_down {
            let candidates = spmv_sparse::<i64, i64, BfsSRing>(adj, &frontier);

            let mut new_ind = Vec::new();
            let mut new_num = Vec::new();
            for (&idx, &val) in candidates.indices().iter().zip(candidates.values().iter()) {
                let i = idx.as_usize();
                if i < parents.local_len() && parents.get_local(i) == -1 {
                    new_ind.push(idx);
                    new_num.push(val);
                    parents.set_local(i, val);
                }
            }
            visited_count += new_ind.len();
            frontier = FullyDistSpVec::from_local(new_ind, new_num, adj.nrow());
        } else {
            // Bottom-up step
            let mut new_ind = Vec::new();
            let mut new_num = Vec::new();

            let frontier_set: std::collections::HashSet<usize> = frontier
                .indices().iter().map(|i| i.as_usize()).collect();

            if let Some(dcsc) = adj.local_mat().dcsc() {
                for col in dcsc.col_iter() {
                    let j = col.col_id.as_usize();
                    if frontier_set.contains(&j) {
                        for (&row, _) in col.row_inds.iter().zip(col.values.iter()) {
                            let i = row.as_usize();
                            if i < parents.local_len() && parents.get_local(i) == -1 {
                                new_ind.push(row);
                                new_num.push(col.col_id);
                                parents.set_local(i, col.col_id);
                            }
                        }
                    }
                }
            }

            let mut combined: Vec<(i64, i64)> = new_ind.into_iter().zip(new_num.into_iter()).collect();
            combined.sort_by_key(|&(i, _)| i);
            combined.dedup_by_key(|t| t.0);

            let new_ind: Vec<i64> = combined.iter().map(|&(i, _)| i).collect();
            let new_num: Vec<i64> = combined.iter().map(|&(_, v)| v).collect();

            visited_count += new_ind.len();
            frontier = FullyDistSpVec::from_local(new_ind, new_num, adj.nrow());
        }
    }

    parents
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bfs_sring() {
        assert_eq!(BfsSRing::id(), -1);
        assert_eq!(BfsSRing::add(&-1, &5), 5);
        assert_eq!(BfsSRing::add(&3, &5), 3);
        assert_eq!(BfsSRing::multiply(&1, &7), 7);
    }
}
