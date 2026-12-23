//! Host-side tensor data used at the backend boundary.

use half::{bf16, f16};

use crate::{DType, Error, Result};

/// Borrowed host data handed to [`crate::Backend::from_host`].
#[derive(Clone, Copy, Debug)]
pub enum HostData<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
    U32(&'a [u32]),
    /// Little-endian raw bytes of `dtype` (e.g. straight from safetensors).
    Raw {
        dtype: DType,
        bytes: &'a [u8],
    },
}

impl HostData<'_> {
    pub fn dtype(&self) -> DType {
        match self {
            HostData::F32(_) => DType::F32,
            HostData::I32(_) => DType::I32,
            HostData::U32(_) => DType::U32,
            HostData::Raw { dtype, .. } => *dtype,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            HostData::F32(d) => d.len(),
            HostData::I32(d) => d.len(),
            HostData::U32(d) => d.len(),
            HostData::Raw { dtype, bytes } => bytes.len() / dtype.size(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decode to f32 values (exact for every supported dtype except large ints).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        Ok(match self {
            HostData::F32(d) => d.to_vec(),
            HostData::I32(d) => d.iter().map(|&x| x as f32).collect(),
            HostData::U32(d) => d.iter().map(|&x| x as f32).collect(),
            HostData::Raw { dtype, bytes } => raw_to_f32(*dtype, bytes)?,
        })
    }
}

/// Decode little-endian raw bytes into f32.
pub fn raw_to_f32(dtype: DType, bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(dtype.size()) {
        return Err(Error::DType(format!("{} bytes is not a multiple of {dtype}", bytes.len())));
    }
    let chunks = bytes.chunks_exact(dtype.size());
    Ok(match dtype {
        DType::F32 => chunks.map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        DType::F16 => chunks.map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32()).collect(),
        DType::BF16 => chunks.map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32()).collect(),
        DType::I32 => chunks.map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        DType::U32 => chunks.map(|c| u32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        DType::I64 => chunks.map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        DType::U8 | DType::Bool => bytes.iter().map(|&b| b as f32).collect(),
    })
}

/// Encode exact values as little-endian `dtype` bytes, rounding each value
/// once (to nearest even). requires: a float dtype.
pub fn f64_to_raw(dtype: DType, values: &[f64]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len() * dtype.size());
    match dtype {
        DType::F32 => values.iter().for_each(|&v| out.extend_from_slice(&(v as f32).to_le_bytes())),
        DType::F16 => values.iter().for_each(|&v| out.extend_from_slice(&f16::from_f64(v).to_le_bytes())),
        DType::BF16 => values.iter().for_each(|&v| out.extend_from_slice(&bf16::from_f64(v).to_le_bytes())),
        other => return Err(Error::DType(format!("f64_to_raw: {other} is not a float dtype"))),
    }
    Ok(out)
}

/// Decode little-endian raw integer bytes into i64.
pub fn raw_to_i64(dtype: DType, bytes: &[u8]) -> Result<Vec<i64>> {
    let chunks = bytes.chunks_exact(dtype.size());
    Ok(match dtype {
        DType::I32 => chunks.map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
        DType::U32 => chunks.map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
        DType::I64 => chunks.map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
        DType::U8 | DType::Bool => bytes.iter().map(|&b| b as i64).collect(),
        other => return Err(Error::DType(format!("{other} is not an integer dtype"))),
    })
}

/// Owned f32 host tensor (pre-processed media, fixtures, readback).
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl HostTensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(Error::shape(format!("shape {shape:?} needs {n} values, got {}", data.len())));
        }
        Ok(Self { shape, data })
    }
}
