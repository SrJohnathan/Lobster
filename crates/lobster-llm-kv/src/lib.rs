//! Experimental KV-cache algorithms kept independent from the inference runtime.

mod aatc;

pub use aatc::{AatcError, dequantize_row, quantize_row};
