//! Matrix Market I/O.
//!
//! Reads and writes sparse matrices in the Matrix Market Exchange Format (.mtx).
//! Supports:
//! - Coordinate (sparse) format
//! - Real, integer, and pattern fields
//! - General and symmetric matrices

use crate::sparse::sp_tuples::SpTuples;
use crate::traits::{IndexType, NumericType, SpMatTrait};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::str::FromStr;

/// Matrix Market field type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmField {
    Real,
    Integer,
    Complex,
    Pattern,
}

/// Matrix Market symmetry type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmSymmetry {
    General,
    Symmetric,
    SkewSymmetric,
    Hermitian,
}

/// Parsed Matrix Market header.
#[derive(Debug, Clone)]
pub struct MmHeader {
    pub nrow: usize,
    pub ncol: usize,
    pub nnz: usize,
    pub field: MmField,
    pub symmetry: MmSymmetry,
}

/// Read a Matrix Market file and return an SpTuples.
///
/// For symmetric matrices, both (i,j) and (j,i) entries are generated
/// (excluding the diagonal duplicate).
pub fn read_matrix_market<IT, NT>(path: &Path) -> io::Result<(MmHeader, SpTuples<IT, NT>)>
where
    IT: IndexType,
    NT: NumericType + FromStr,
    <NT as FromStr>::Err: std::fmt::Debug,
{
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    // Parse banner line
    let banner = lines
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty file"))??;

    let tokens: Vec<&str> = banner.split_whitespace().collect();
    if tokens.len() < 5 || tokens[0] != "%%MatrixMarket" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Matrix Market banner",
        ));
    }

    if tokens[1].to_lowercase() != "matrix" || tokens[2].to_lowercase() != "coordinate" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Only coordinate (sparse) format is supported",
        ));
    }

    let field = match tokens[3].to_lowercase().as_str() {
        "real" => MmField::Real,
        "integer" => MmField::Integer,
        "pattern" => MmField::Pattern,
        "complex" => MmField::Complex,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported field type: {}", tokens[3]),
            ))
        }
    };

    let symmetry = match tokens[4].to_lowercase().as_str() {
        "general" => MmSymmetry::General,
        "symmetric" => MmSymmetry::Symmetric,
        "skew-symmetric" => MmSymmetry::SkewSymmetric,
        "hermitian" => MmSymmetry::Hermitian,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported symmetry: {}", tokens[4]),
            ))
        }
    };

    // Skip comment lines
    let mut size_line = String::new();
    for line in &mut lines {
        let line = line?;
        let trimmed = line.trim();
        if !trimmed.starts_with('%') && !trimmed.is_empty() {
            size_line = trimmed.to_string();
            break;
        }
    }

    // Parse size line: rows cols nnz
    let size_tokens: Vec<&str> = size_line.split_whitespace().collect();
    if size_tokens.len() < 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid size line",
        ));
    }
    let nrow: usize = size_tokens[0].parse().map_err(|e| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Parse error: {:?}", e))
    })?;
    let ncol: usize = size_tokens[1].parse().map_err(|e| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Parse error: {:?}", e))
    })?;
    let nnz: usize = size_tokens[2].parse().map_err(|e| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Parse error: {:?}", e))
    })?;

    let header = MmHeader {
        nrow,
        ncol,
        nnz,
        field,
        symmetry,
    };

    // Parse entries
    let capacity = if symmetry == MmSymmetry::Symmetric {
        nnz * 2
    } else {
        nnz
    };
    let mut tuples = Vec::with_capacity(capacity);

    for line in lines {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() < 2 {
            continue;
        }

        let row: usize = tokens[0].parse().map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("Parse error: {:?}", e))
        })?;
        let col: usize = tokens[1].parse().map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("Parse error: {:?}", e))
        })?;

        // Matrix Market uses 1-based indexing
        let r = IT::from_usize(row - 1);
        let c = IT::from_usize(col - 1);

        let val = if field == MmField::Pattern {
            NT::one()
        } else {
            tokens[2].parse::<NT>().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Parse error: {:?}", e))
            })?
        };

        tuples.push((r, c, val));

        // For symmetric matrices, add the transpose entry (if not on diagonal)
        if symmetry == MmSymmetry::Symmetric && row != col {
            tuples.push((c, r, val));
        }
    }

    let sp = SpTuples::from_tuples(IT::from_usize(nrow), IT::from_usize(ncol), tuples, false);
    Ok((header, sp))
}

/// Write a sparse matrix in Matrix Market format.
pub fn write_matrix_market<IT, NT>(
    path: &Path,
    tuples: &SpTuples<IT, NT>,
    field: MmField,
    symmetry: MmSymmetry,
) -> io::Result<()>
where
    IT: IndexType + std::fmt::Display,
    NT: NumericType + std::fmt::Display,
{
    let mut file = File::create(path)?;

    let field_str = match field {
        MmField::Real => "real",
        MmField::Integer => "integer",
        MmField::Pattern => "pattern",
        MmField::Complex => "complex",
    };

    let sym_str = match symmetry {
        MmSymmetry::General => "general",
        MmSymmetry::Symmetric => "symmetric",
        MmSymmetry::SkewSymmetric => "skew-symmetric",
        MmSymmetry::Hermitian => "hermitian",
    };

    writeln!(
        file,
        "%%MatrixMarket matrix coordinate {} {}",
        field_str, sym_str
    )?;
    writeln!(file, "% Generated by CombBLAS-Rust")?;

    let nnz_to_write = if symmetry == MmSymmetry::Symmetric {
        // Only write lower triangle
        tuples
            .iter()
            .filter(|(r, c, _)| r.as_usize() >= c.as_usize())
            .count()
    } else {
        tuples.len()
    };

    writeln!(
        file,
        "{} {} {}",
        tuples.nrow().as_usize(),
        tuples.ncol().as_usize(),
        nnz_to_write
    )?;

    for &(r, c, v) in tuples.iter() {
        if symmetry == MmSymmetry::Symmetric && r.as_usize() < c.as_usize() {
            continue;
        }
        // Matrix Market uses 1-based indexing
        if field == MmField::Pattern {
            writeln!(file, "{} {}", r.as_usize() + 1, c.as_usize() + 1)?;
        } else {
            writeln!(file, "{} {} {}", r.as_usize() + 1, c.as_usize() + 1, v)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as IoWrite;

    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn write_temp_mtx(content: &str) -> std::path::PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir();
        let path = dir.join(format!("combblas_test_{}_{}.mtx", std::process::id(), id));
        let mut f = File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        path
    }

    #[test]
    fn test_read_general_real() {
        let content = "%%MatrixMarket matrix coordinate real general\n\
                        % comment\n\
                        3 3 4\n\
                        1 1 1.0\n\
                        1 3 2.0\n\
                        2 1 3.0\n\
                        3 3 4.0\n";
        let path = write_temp_mtx(content);
        let (header, sp) = read_matrix_market::<i64, f64>(&path).unwrap();
        assert_eq!(header.nrow, 3);
        assert_eq!(header.ncol, 3);
        assert_eq!(header.nnz, 4);
        assert_eq!(sp.len(), 4);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_read_symmetric_pattern() {
        let content = "%%MatrixMarket matrix coordinate pattern symmetric\n\
                        3 3 2\n\
                        2 1\n\
                        3 1\n";
        let path = write_temp_mtx(content);
        let (header, sp) = read_matrix_market::<i64, f64>(&path).unwrap();
        assert_eq!(header.symmetry, MmSymmetry::Symmetric);
        // 2 entries + 2 transpose entries = 4 total
        assert_eq!(sp.len(), 4);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_roundtrip() {
        let tuples = vec![
            (0i64, 0i64, 1.0f64),
            (0, 2, 2.0),
            (1, 0, 3.0),
            (2, 2, 4.0),
        ];
        let sp = SpTuples::from_tuples(3, 3, tuples, false);

        let path = std::env::temp_dir().join(format!("combblas_roundtrip_{}.mtx", std::process::id()));
        write_matrix_market(&path, &sp, MmField::Real, MmSymmetry::General).unwrap();

        let (_, sp2) = read_matrix_market::<i64, f64>(&path).unwrap();
        assert_eq!(sp2.len(), 4);
        std::fs::remove_file(&path).ok();
    }
}
