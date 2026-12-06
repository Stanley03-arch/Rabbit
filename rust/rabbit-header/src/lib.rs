//! Minimal parser for the Rabbit on-disk header (`RABBIT01`).
//!
//! Pure safe Rust — no mmap, no expert loads. Useful for tooling,
//! validation, and future FFI bridges into the C engine.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// On-disk header size (packed).
pub const HEADER_SIZE: usize = 8 + 4 + 4 + 4 * 6 + 8 * 3 + 4 * 2 + 64 + 128;

/// Magic bytes written by the C engine / converters.
pub const MAGIC: &[u8; 8] = b"RABBIT01";

#[derive(Debug, Clone)]
pub struct RabbitHeader {
    pub version: u32,
    pub n_layers: u32,
    pub hidden_dim: u32,
    pub vocab_size: u32,
    pub n_experts: u32,
    pub experts_per_token: u32,
    pub expert_dim: u32,
    pub dense_size: u64,
    pub expert_size: u64,
    pub total_experts_size: u64,
    pub dense_quant: u32,
    pub expert_quant: u32,
    pub name: String,
    /// Little-endian u32s in reserved: n_heads, n_kv_heads, head_dim, n_shared.
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub n_shared_experts: u32,
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

impl RabbitHeader {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_SIZE {
            return Err(format!(
                "header too short: {} bytes (need {})",
                bytes.len(),
                HEADER_SIZE
            ));
        }
        if &bytes[0..8] != MAGIC {
            return Err("invalid magic (not a Rabbit model)".into());
        }

        let version = read_u32(bytes, 8);
        if version != 1 {
            return Err(format!("unsupported format version {version}"));
        }

        // layout matches src/rabbit.h RabbitHeader (pack 1)
        let mut o = 12; // after magic + version
        let _header_size = read_u32(bytes, o);
        o += 4;
        let n_layers = read_u32(bytes, o);
        o += 4;
        let hidden_dim = read_u32(bytes, o);
        o += 4;
        let vocab_size = read_u32(bytes, o);
        o += 4;
        let n_experts = read_u32(bytes, o);
        o += 4;
        let experts_per_token = read_u32(bytes, o);
        o += 4;
        let expert_dim = read_u32(bytes, o);
        o += 4;
        let dense_size = read_u64(bytes, o);
        o += 8;
        let expert_size = read_u64(bytes, o);
        o += 8;
        let total_experts_size = read_u64(bytes, o);
        o += 8;
        let dense_quant = read_u32(bytes, o);
        o += 4;
        let expert_quant = read_u32(bytes, o);
        o += 4;

        let name_raw = &bytes[o..o + 64];
        o += 64;
        let name = name_raw
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| b as char)
            .collect();

        let reserved = &bytes[o..o + 128];
        let n_heads = u32::from_le_bytes(reserved[0..4].try_into().unwrap());
        let n_kv_heads = u32::from_le_bytes(reserved[4..8].try_into().unwrap());
        let head_dim = u32::from_le_bytes(reserved[8..12].try_into().unwrap());
        let n_shared_experts = u32::from_le_bytes(reserved[12..16].try_into().unwrap());

        Ok(Self {
            version,
            n_layers,
            hidden_dim,
            vocab_size,
            n_experts,
            experts_per_token,
            expert_dim,
            dense_size,
            expert_size,
            total_experts_size,
            dense_quant,
            expert_quant,
            name,
            n_heads,
            n_kv_heads,
            head_dim,
            n_shared_experts,
        })
    }

    pub fn from_path(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut buf = vec![0u8; HEADER_SIZE];
        f.read_exact(&mut buf)?;
        Self::parse(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short() {
        assert!(RabbitHeader::parse(&[0u8; 16]).is_err());
    }

    #[test]
    fn rejects_bad_magic() {
        let mut buf = vec![0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(b"NOTRABBT");
        assert!(RabbitHeader::parse(&buf).is_err());
    }
}
