//! CommGrid: 2D processor grid for distributed sparse matrix operations.
//!
//! Maps processes onto a 2D grid (rows × cols). Each process is identified
//! by its (proc_row, proc_col) coordinate.
//!
//! When the `distributed` feature is enabled, this wraps real MPI communicators.
//! Without `distributed`, it operates as a single-process (1×1) grid.

#[cfg(feature = "distributed")]
use mpi::topology::{Communicator, SimpleCommunicator};
#[cfg(feature = "distributed")]
use mpi::traits::*;

/// A 2D processor grid.
///
/// For a grid of size `gr_rows × gr_cols`:
/// - Process with rank `r` is at position `(r / gr_cols, r % gr_cols)`
/// - `row_world`: communicator for all processes in the same row
/// - `col_world`: communicator for all processes in the same column
#[derive(Debug)]
pub struct CommGrid {
    #[cfg(feature = "distributed")]
    world: SimpleCommunicator,
    #[cfg(feature = "distributed")]
    row_world: SimpleCommunicator,
    #[cfg(feature = "distributed")]
    col_world: SimpleCommunicator,
    gr_rows: i32,
    gr_cols: i32,
    my_proc_row: i32,
    my_proc_col: i32,
    my_rank: i32,
}

impl CommGrid {
    /// Create a single-process 1×1 grid (no MPI required).
    pub fn single_process() -> Self {
        CommGrid {
            #[cfg(feature = "distributed")]
            world: {
                panic!("Use CommGrid::new() with MPI communicator for distributed mode")
            },
            #[cfg(feature = "distributed")]
            row_world: {
                panic!("Use CommGrid::new() with MPI communicator for distributed mode")
            },
            #[cfg(feature = "distributed")]
            col_world: {
                panic!("Use CommGrid::new() with MPI communicator for distributed mode")
            },
            gr_rows: 1,
            gr_cols: 1,
            my_proc_row: 0,
            my_proc_col: 0,
            my_rank: 0,
        }
    }

    /// Create a new 2D processor grid from MPI communicator.
    ///
    /// If `nrow_procs` and `ncol_procs` are both 0, the grid dimensions are
    /// chosen automatically to be as square as possible.
    #[cfg(feature = "distributed")]
    pub fn new(world: SimpleCommunicator, nrow_procs: i32, ncol_procs: i32) -> Self {
        let nprocs = world.size();
        let rank = world.rank();

        let (gr_rows, gr_cols) = if nrow_procs == 0 && ncol_procs == 0 {
            let sq = (nprocs as f64).sqrt() as i32;
            let mut rows = sq;
            while nprocs % rows != 0 {
                rows -= 1;
            }
            (rows, nprocs / rows)
        } else {
            assert_eq!(
                nrow_procs * ncol_procs,
                nprocs,
                "Grid dimensions {}x{} don't match {} processes",
                nrow_procs, ncol_procs, nprocs
            );
            (nrow_procs, ncol_procs)
        };

        let my_proc_row = rank / gr_cols;
        let my_proc_col = rank % gr_cols;

        let row_world = world
            .split_by_color(mpi::topology::Color::with_value(my_proc_row))
            .unwrap();
        let col_world = world
            .split_by_color(mpi::topology::Color::with_value(my_proc_col))
            .unwrap();

        CommGrid {
            world,
            row_world,
            col_world,
            gr_rows,
            gr_cols,
            my_proc_row,
            my_proc_col,
            my_rank: rank,
        }
    }

    /// Total number of processes.
    pub fn size(&self) -> i32 {
        self.gr_rows * self.gr_cols
    }

    /// Number of rows in the processor grid.
    pub fn grid_rows(&self) -> i32 {
        self.gr_rows
    }

    /// Number of columns in the processor grid.
    pub fn grid_cols(&self) -> i32 {
        self.gr_cols
    }

    /// This process's row coordinate.
    pub fn proc_row(&self) -> i32 {
        self.my_proc_row
    }

    /// This process's column coordinate.
    pub fn proc_col(&self) -> i32 {
        self.my_proc_col
    }

    /// This process's rank.
    pub fn rank(&self) -> i32 {
        self.my_rank
    }

    /// Get the rank of the process at grid position (row, col).
    pub fn get_rank(&self, row: i32, col: i32) -> i32 {
        row * self.gr_cols + col
    }

    /// This process's rank within its row communicator.
    pub fn rank_in_proc_row(&self) -> i32 {
        #[cfg(feature = "distributed")]
        {
            self.row_world.rank()
        }
        #[cfg(not(feature = "distributed"))]
        {
            0
        }
    }

    /// This process's rank within its column communicator.
    pub fn rank_in_proc_col(&self) -> i32 {
        #[cfg(feature = "distributed")]
        {
            self.col_world.rank()
        }
        #[cfg(not(feature = "distributed"))]
        {
            0
        }
    }

    /// Check if another rank is in the same processor row.
    pub fn on_same_proc_row(&self, other_rank: i32) -> bool {
        other_rank / self.gr_cols == self.my_proc_row
    }

    /// Check if another rank is in the same processor column.
    pub fn on_same_proc_col(&self, other_rank: i32) -> bool {
        other_rank % self.gr_cols == self.my_proc_col
    }

    /// Get the diagonal rank: the process at (i, i).
    pub fn diag_of_proc_row(&self) -> i32 {
        self.get_rank(self.my_proc_row, self.my_proc_row % self.gr_cols)
    }

    /// Get the complement rank: for P(i,j), returns rank of P(j,i).
    pub fn complement_rank(&self) -> i32 {
        self.get_rank(self.my_proc_col, self.my_proc_row)
    }

    /// Reference to the world communicator.
    #[cfg(feature = "distributed")]
    pub fn world(&self) -> &SimpleCommunicator {
        &self.world
    }

    /// Reference to the row communicator.
    #[cfg(feature = "distributed")]
    pub fn row_world(&self) -> &SimpleCommunicator {
        &self.row_world
    }

    /// Reference to the column communicator.
    #[cfg(feature = "distributed")]
    pub fn col_world(&self) -> &SimpleCommunicator {
        &self.col_world
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_process_grid() {
        let grid = CommGrid::single_process();
        assert_eq!(grid.size(), 1);
        assert_eq!(grid.grid_rows(), 1);
        assert_eq!(grid.grid_cols(), 1);
        assert_eq!(grid.rank(), 0);
        assert_eq!(grid.proc_row(), 0);
        assert_eq!(grid.proc_col(), 0);
    }
}
