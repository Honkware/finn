use std::fs;
use std::path::Path;
use std::sync::LazyLock;

pub const FINN_MAGIC: [u8; 8] = *b"FINNWT01";
pub const FINN_FORMAT_VERSION: u32 = 1;
pub const FINN_HEADER_SIZE: usize = 64;
pub const FINN_ENTRY_SIZE: usize = 64;
pub const FINN_TENSOR_ALIGN: usize = 64;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    Fp16 = 0,
    Int8 = 1,
    Fp8 = 2,
}

impl QuantMode {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Fp16),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Fp8),
            other => Err(format!("unknown quant_mode value: {other}")),
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDtype {
    F32 = 0,
    F16 = 1,
    I8 = 2,
    Fp8E4M3 = 3,
}

impl TensorDtype {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::I8),
            3 => Ok(Self::Fp8E4M3),
            other => Err(format!("unknown tensor dtype value: {other}")),
        }
    }

    pub fn elem_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::I8 | Self::Fp8E4M3 => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinnModelSpec {
    pub d_model: u32,
    pub n_heads: u32,
    pub d_ff: u32,
    pub n_prelude: u32,
    pub n_loop_layers: u32,
    pub k_tier1: u32,
    pub k_tier2: u32,
    pub n_coda: u32,
    pub smolgen_hidden: u32,
    pub smolgen_gen_sz: u32,
    pub quant_mode: QuantMode,
    pub flags: u32,
}

impl Default for FinnModelSpec {
    fn default() -> Self {
        Self {
            d_model: 768,
            n_heads: 24,
            d_ff: 1536,
            n_prelude: 2,
            n_loop_layers: 4,
            k_tier1: 2,
            k_tier2: 4,
            n_coda: 2,
            smolgen_hidden: 256,
            smolgen_gen_sz: 256,
            quant_mode: QuantMode::Int8,
            flags: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    pub name_hash: u64,
    pub dtype: TensorDtype,
    pub shape: Vec<u32>,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub crc32: u32,
}

pub struct TensorInput<'a> {
    pub name: &'a str,
    pub dtype: TensorDtype,
    pub shape: &'a [u32],
    pub data: &'a [u8],
}

#[derive(Clone, Debug)]
pub struct FinnWeights {
    pub spec: FinnModelSpec,
    pub tensors: Vec<TensorDesc>,
    data: Vec<u8>,
}

impl FinnWeights {
    pub fn tensor(&self, name: &str) -> Option<(&TensorDesc, &[u8])> {
        let target = fnv1a_64(name.as_bytes());
        let desc = self
            .tensors
            .iter()
            .find(|t| t.name_hash == target && t.name == name)?;
        let start = desc.byte_offset as usize;
        let end = start + desc.byte_len as usize;
        Some((desc, &self.data[start..end]))
    }

    pub fn tensor_by_hash(&self, hash: u64) -> Option<(&TensorDesc, &[u8])> {
        let desc = self.tensors.iter().find(|t| t.name_hash == hash)?;
        let start = desc.byte_offset as usize;
        let end = start + desc.byte_len as usize;
        Some((desc, &self.data[start..end]))
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.data
    }
}

/// FNV-1a 64-bit hash used to key tensor directory entries across Python and Rust.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

static CRC32_TABLE: LazyLock<[u32; 256]> = LazyLock::new(|| {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
});

/// IEEE 802.3 CRC32 matching zlib.crc32.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let table = &*CRC32_TABLE;
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xff) as usize;
        crc = (crc >> 8) ^ table[idx];
    }
    !crc
}

pub fn encode_finn_weights(
    spec: &FinnModelSpec,
    tensors: &[TensorInput<'_>],
) -> Result<Vec<u8>, String> {
    let mut string_table = Vec::new();
    let mut name_spans = Vec::with_capacity(tensors.len());

    for t in tensors {
        if t.shape.len() > 4 {
            return Err(format!(
                "tensor '{}' has {} dims; max supported is 4",
                t.name,
                t.shape.len()
            ));
        }
        let expected_elems: usize = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| format!("tensor '{}' shape overflow", t.name))?;
        let expected_bytes = expected_elems
            .checked_mul(t.dtype.elem_size())
            .ok_or_else(|| format!("tensor '{}' byte length overflow", t.name))?;
        if t.data.len() != expected_bytes {
            return Err(format!(
                "tensor '{}' payload is {} bytes, expected {} for shape {:?} {:?}",
                t.name,
                t.data.len(),
                expected_bytes,
                t.shape,
                t.dtype
            ));
        }
        let name_off = u32::try_from(string_table.len())
            .map_err(|_| "string table exceeds u32 offset".to_string())?;
        let name_bytes = t.name.as_bytes();
        let name_len = u32::try_from(name_bytes.len())
            .map_err(|_| format!("tensor '{}' name too long", t.name))?;
        string_table.extend_from_slice(name_bytes);
        name_spans.push((name_off, name_len));
    }

    let dir_bytes = tensors
        .len()
        .checked_mul(FINN_ENTRY_SIZE)
        .ok_or_else(|| "tensor directory size overflow".to_string())?;
    let meta_end = FINN_HEADER_SIZE + dir_bytes + string_table.len();
    let mut cursor = (meta_end + FINN_TENSOR_ALIGN - 1) & !(FINN_TENSOR_ALIGN - 1);

    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(cursor);
        let next = cursor
            .checked_add(t.data.len())
            .ok_or_else(|| "file size overflow".to_string())?;
        cursor = (next + FINN_TENSOR_ALIGN - 1) & !(FINN_TENSOR_ALIGN - 1);
    }

    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&FINN_MAGIC);
    let header_words: [u32; 14] = [
        FINN_FORMAT_VERSION,
        spec.d_model,
        spec.n_heads,
        spec.d_ff,
        spec.n_prelude,
        spec.n_loop_layers,
        spec.k_tier1,
        spec.k_tier2,
        spec.n_coda,
        spec.smolgen_hidden,
        spec.smolgen_gen_sz,
        spec.quant_mode as u32,
        spec.flags,
        u32::try_from(tensors.len()).map_err(|_| "too many tensors".to_string())?,
    ];
    for word in header_words {
        out.extend_from_slice(&word.to_le_bytes());
    }
    debug_assert_eq!(out.len(), FINN_HEADER_SIZE);

    for (i, t) in tensors.iter().enumerate() {
        let mut shape4 = [0u32; 4];
        for (slot, &dim) in shape4.iter_mut().zip(t.shape.iter()) {
            *slot = dim;
        }
        let (name_off, name_len) = name_spans[i];
        out.extend_from_slice(&fnv1a_64(t.name.as_bytes()).to_le_bytes());
        out.extend_from_slice(&(t.dtype as u32).to_le_bytes());
        out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for dim in shape4 {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&(offsets[i] as u64).to_le_bytes());
        out.extend_from_slice(&(t.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&crc32_ieee(t.data).to_le_bytes());
        out.extend_from_slice(&name_off.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }

    out.extend_from_slice(&string_table);
    for (i, t) in tensors.iter().enumerate() {
        out.resize(offsets[i], 0);
        out.extend_from_slice(t.data);
    }
    out.resize(cursor, 0);
    Ok(out)
}

pub fn write_finn_weights(
    path: impl AsRef<Path>,
    spec: &FinnModelSpec,
    tensors: &[TensorInput<'_>],
) -> Result<(), String> {
    let encoded = encode_finn_weights(spec, tensors)?;
    fs::write(path.as_ref(), encoded)
        .map_err(|e| format!("write {}: {e}", path.as_ref().display()))
}

pub fn parse_finn_weights(bytes: Vec<u8>) -> Result<FinnWeights, String> {
    if bytes.len() < FINN_HEADER_SIZE {
        return Err(format!(
            "finn weights truncated: {} bytes (minimum {})",
            bytes.len(),
            FINN_HEADER_SIZE
        ));
    }
    if bytes[..8] != FINN_MAGIC {
        return Err("invalid finn magic header".to_string());
    }

    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ])
    };

    let version = read_u32(8);
    if version != FINN_FORMAT_VERSION {
        return Err(format!(
            "unsupported finn weight version {version} (expected {FINN_FORMAT_VERSION})"
        ));
    }

    let spec = FinnModelSpec {
        d_model: read_u32(12),
        n_heads: read_u32(16),
        d_ff: read_u32(20),
        n_prelude: read_u32(24),
        n_loop_layers: read_u32(28),
        k_tier1: read_u32(32),
        k_tier2: read_u32(36),
        n_coda: read_u32(40),
        smolgen_hidden: read_u32(44),
        smolgen_gen_sz: read_u32(48),
        quant_mode: QuantMode::from_u32(read_u32(52))?,
        flags: read_u32(56),
    };
    let tensor_count = read_u32(60) as usize;
    let dir_end = FINN_HEADER_SIZE
        .checked_add(
            tensor_count
                .checked_mul(FINN_ENTRY_SIZE)
                .ok_or_else(|| "tensor directory length overflow".to_string())?,
        )
        .ok_or_else(|| "tensor directory offset overflow".to_string())?;
    if dir_end > bytes.len() {
        return Err("finn weights truncated inside tensor directory".to_string());
    }

    let mut tensors = Vec::with_capacity(tensor_count);
    let mut prev_end: u64 = 0;

    for i in 0..tensor_count {
        let base = FINN_HEADER_SIZE + i * FINN_ENTRY_SIZE;
        let name_hash = read_u64(base);
        let dtype = TensorDtype::from_u32(read_u32(base + 8))?;
        let ndim = read_u32(base + 12) as usize;
        if ndim > 4 {
            return Err(format!("tensor #{i} has invalid ndim {ndim}"));
        }
        let mut shape = Vec::with_capacity(ndim);
        for d in 0..ndim {
            shape.push(read_u32(base + 16 + d * 4));
        }
        let byte_offset = read_u64(base + 32);
        let byte_len = read_u64(base + 40);
        let crc32 = read_u32(base + 48);
        let name_off = read_u32(base + 52) as usize;
        let name_len = read_u32(base + 56) as usize;

        if byte_offset % (FINN_TENSOR_ALIGN as u64) != 0 {
            return Err(format!(
                "tensor #{i} offset {byte_offset} is not {FINN_TENSOR_ALIGN}-byte aligned"
            ));
        }
        let name_start = dir_end
            .checked_add(name_off)
            .ok_or_else(|| format!("tensor #{i} name offset overflow"))?;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| format!("tensor #{i} name end overflow"))?;
        if name_end > bytes.len() {
            return Err(format!("tensor #{i} name out of bounds"));
        }
        let name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|_| format!("tensor #{i} name is not valid UTF-8"))?
            .to_string();
        if fnv1a_64(name.as_bytes()) != name_hash {
            return Err(format!("tensor '{name}' name_hash mismatch"));
        }
        if (byte_offset as usize) < name_end {
            return Err(format!(
                "tensor '{name}' payload overlaps metadata string table"
            ));
        }

        let payload_end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| format!("tensor '{name}' payload range overflow"))?;
        if (payload_end as usize) > bytes.len() {
            return Err(format!("tensor '{name}' payload extends past EOF"));
        }
        if prev_end > 0 && byte_offset < prev_end {
            return Err(format!("tensor '{name}' overlaps preceding payload"));
        }
        prev_end = payload_end;

        let expected_elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| format!("tensor '{name}' shape overflow"))?;
        let expected_bytes = expected_elems
            .checked_mul(dtype.elem_size())
            .ok_or_else(|| format!("tensor '{name}' expected size overflow"))?;
        if byte_len as usize != expected_bytes {
            return Err(format!(
                "tensor '{name}' length {byte_len} does not match shape/dtype ({expected_bytes})"
            ));
        }

        let slice = &bytes[byte_offset as usize..payload_end as usize];
        let actual_crc = crc32_ieee(slice);
        if actual_crc != crc32 {
            return Err(format!(
                "tensor '{name}' CRC32 mismatch: expected 0x{crc32:08x}, got 0x{actual_crc:08x}"
            ));
        }

        tensors.push(TensorDesc {
            name,
            name_hash,
            dtype,
            shape,
            byte_offset,
            byte_len,
            crc32,
        });
    }

    Ok(FinnWeights {
        spec,
        tensors,
        data: bytes,
    })
}

pub fn load_finn_weights(path: impl AsRef<Path>) -> Result<FinnWeights, String> {
    let bytes =
        fs::read(path.as_ref()).map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
    parse_finn_weights(bytes)
}

pub const FINN_MAX_PRELUDE: usize = 4;
pub const FINN_MAX_LOOP: usize = 24;
pub const FINN_MAX_CODA: usize = 4;

const F16_ONE_BITS: u16 = 0x3c00;

/// Converts IEEE-754 binary32 to binary16 using round-to-nearest-even,
/// clamping finite overflows to +/-65504.0 so weight packing never injects Inf.
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7bff;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = 0x0080_0000u32 | mant;
        let shift = (14 - unbiased) as u32;
        let half = 1u32 << (shift - 1);
        let dropped = m & ((1u32 << shift) - 1);
        let mut sub = m >> shift;
        if dropped > half || (dropped == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let mut h = ((unbiased as u32) << 10) | (mant >> 13);
    let dropped = mant & 0x1fff;
    if dropped > 0x1000 || (dropped == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    if h >= 0x7c00 {
        return sign | 0x7bff;
    }
    sign | (h as u16)
}

/// Builds the canonical 1,858-entry White-perspective Lc0 policy move table
/// matching `crates/finn-core/src/encode.rs` and `finn_fill_policy_move_table`
/// in `csrc/finn_kernels.h`.
/// Entry layout: bits `0..6` = `from_sq`, `6..12` = `to_sq`, `12..14` = `promo` (0=none, 1=N, 2=B, 3=R).
pub fn build_policy_move_table() -> [u16; crate::POLICY_SIZE] {
    let queen_dirs: [(i32, i32); 8] = [
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
        (-1, 0),
        (-1, 1),
    ];
    let knight_dirs: [(i32, i32); 8] = [
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    ];

    let mut table = [0u16; crate::POLICY_SIZE];
    let mut next = 0usize;

    for from_i in 0..crate::BOARD_SQUARES {
        let f0 = (from_i & 7) as i32;
        let r0 = (from_i >> 3) as i32;
        for &(df, dr) in &queen_dirs {
            let mut f = f0 + df;
            let mut r = r0 + dr;
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let to_i = (r * 8 + f) as u16;
                table[next] = (from_i as u16 & 63) | ((to_i & 63) << 6);
                next += 1;
                f += df;
                r += dr;
            }
        }
        for &(df, dr) in &knight_dirs {
            let f = f0 + df;
            let r = r0 + dr;
            if (0..8).contains(&f) && (0..8).contains(&r) {
                let to_i = (r * 8 + f) as u16;
                table[next] = (from_i as u16 & 63) | ((to_i & 63) << 6);
                next += 1;
            }
        }
    }
    debug_assert_eq!(next, 1792);

    for file in 0..8i32 {
        let from_i = (6 * 8 + file) as u16;
        for df in [-1i32, 0, 1] {
            let tf = file + df;
            if !(0..8).contains(&tf) {
                continue;
            }
            let to_i = (7 * 8 + tf) as u16;
            for promo in 1u16..=3 {
                table[next] = (from_i & 63) | ((to_i & 63) << 6) | ((promo & 3) << 12);
                next += 1;
            }
        }
    }
    debug_assert_eq!(next, crate::POLICY_SIZE);
    table
}

pub const FINN_POLICY_DIM: usize = 64;

/// Exact FP16 element count of the flat GPU weight slab matching
/// `compute_weight_slab_elems` in `csrc/graph_runner.cu`.
pub fn compute_weight_slab_elems(spec: &FinnModelSpec) -> usize {
    let d = spec.d_model as usize;
    let h = spec.n_heads as usize;
    let ff = spec.d_ff as usize;
    let sh = spec.smolgen_hidden as usize;
    let sg = spec.smolgen_gen_sz as usize;
    let k_steps = (spec.k_tier1.max(spec.k_tier2) as usize).max(1);
    let total_layers =
        spec.n_prelude as usize + spec.n_loop_layers as usize + spec.n_coda as usize;
    let per_layer = d
        + (3 * d * d)
        + (d * d)
        + (d * 32)
        + (sh * crate::BOARD_SQUARES * 32)
        + (h * sg * sh)
        + d
        + (ff * d)
        + (ff * d)
        + (d * ff);
    let shared = (crate::INPUT_PLANES * d)
        + (crate::BOARD_SQUARES * d)
        + (k_steps * d)
        + (sg * crate::BOARD_SQUARES * crate::BOARD_SQUARES)
        + d
        + (5 * d)
        + 5
        + (FINN_POLICY_DIM * d)
        + (FINN_POLICY_DIM * d)
        + (3 * FINN_POLICY_DIM);
    shared + total_layers * per_layer
}

fn decode_tensor_f16(weights: &FinnWeights, name: &str) -> Option<(Vec<u32>, Vec<u16>)> {
    let (desc, data) = weights.tensor(name)?;
    let out = match desc.dtype {
        TensorDtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect(),
        TensorDtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32_to_f16(f32::from_le_bytes(c)))
            .collect(),
        TensorDtype::I8 => {
            let scale_name = format!("{name}.scale");
            let scales: Vec<f32> = weights
                .tensor(&scale_name)
                .filter(|(sd, _)| sd.dtype == TensorDtype::F32)
                .map(|(_, sb)| {
                    sb.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect()
                })
                .unwrap_or_default();
            let out_ch = desc.shape.first().copied().unwrap_or(1).max(1) as usize;
            let inner = (data.len() / out_ch).max(1);
            data.iter()
                .enumerate()
                .map(|(idx, &raw)| {
                    let s = if scales.len() == out_ch {
                        scales[idx / inner]
                    } else if let Some(&s0) = scales.first() {
                        s0
                    } else {
                        1.0
                    };
                    f32_to_f16((raw as i8 as f32) * s)
                })
                .collect()
        }
        TensorDtype::Fp8E4M3 => {
            let scale_name = format!("{name}.scale");
            let scale = weights
                .tensor(&scale_name)
                .filter(|(sd, sb)| sd.dtype == TensorDtype::F32 && sb.len() >= 4)
                .map(|(_, sb)| f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]))
                .unwrap_or(1.0);
            data.iter()
                .map(|&b| {
                    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
                    let exp = ((b >> 3) & 0x0f) as i32;
                    let mant = (b & 0x07) as f32;
                    let mag = if exp == 0 {
                        mant * (1.0f32 / 512.0f32)
                    } else {
                        (1.0f32 + mant * 0.125f32) * 2.0f32.powi(exp - 7)
                    };
                    f32_to_f16(sign * mag * scale)
                })
                .collect()
        }
    };
    Some((desc.shape.clone(), out))
}

fn fill_named_slot(
    weights: &FinnWeights,
    aliases: &[&str],
    dst: &mut [u16],
    transpose_2d: Option<(usize, usize)>,
    default_bits: u16,
) -> bool {
    dst.fill(default_bits);
    for &name in aliases {
        if let Some((shape, vals)) = decode_tensor_f16(weights, name) {
            if let Some((want_rows, want_cols)) = transpose_2d
                && shape.len() == 2
                && shape[0] as usize == want_cols
                && shape[1] as usize == want_rows
                && want_rows != want_cols
                && vals.len() == want_rows * want_cols
                && dst.len() == want_rows * want_cols
            {
                for r in 0..want_rows {
                    for c in 0..want_cols {
                        dst[r * want_cols + c] = vals[c * want_rows + r];
                    }
                }
                return true;
            }
            let n = vals.len().min(dst.len());
            dst[..n].copy_from_slice(&vals[..n]);
            return true;
        }
    }
    false
}

/// Unpacks named `FINNWT01` tensors (F32, F16, per-channel I8 + `.scale`, or FP8)
/// into the flat FP16 slab layout expected by `bind_weight_views` in `csrc/graph_runner.cu`.
pub fn pack_weights_f16_slab(weights: &FinnWeights) -> Vec<u16> {
    let spec = weights.spec;
    let d = spec.d_model as usize;
    let h = spec.n_heads as usize;
    let ff = spec.d_ff as usize;
    let sh = spec.smolgen_hidden as usize;
    let sg = spec.smolgen_gen_sz as usize;
    let k_steps = (spec.k_tier1.max(spec.k_tier2) as usize).max(1);

    let total = compute_weight_slab_elems(&spec);
    let mut slab = vec![0u16; total];
    let mut cur = 0usize;

    let mut take = |len: usize| -> std::ops::Range<usize> {
        let start = cur;
        cur += len;
        start..cur
    };

    let r = take(crate::INPUT_PLANES * d);
    fill_named_slot(
        weights,
        &["input_embed", "input_proj.weight", "input.embed.w"],
        &mut slab[r],
        Some((crate::INPUT_PLANES, d)),
        0,
    );

    let r = take(crate::BOARD_SQUARES * d);
    fill_named_slot(weights, &["pos_embed"], &mut slab[r], None, 0);

    let r = take(k_steps * d);
    fill_named_slot(weights, &["loop_step_embed"], &mut slab[r], None, 0);

    let r = take(sg * crate::BOARD_SQUARES * crate::BOARD_SQUARES);
    fill_named_slot(
        weights,
        &["smol_weight_gen", "smolgen.weight_gen", "smolgen_weight_gen"],
        &mut slab[r],
        None,
        0,
    );

    let r = take(d);
    fill_named_slot(
        weights,
        &["final_ln_gamma", "final_norm.weight"],
        &mut slab[r],
        None,
        F16_ONE_BITS,
    );

    let r = take(5 * d);
    fill_named_slot(
        weights,
        &[
            "value_head_w",
            "value_head.weight",
            "wdl_head",
            "value.head.w",
            "value.embed.w",
        ],
        &mut slab[r],
        None,
        0,
    );

    let r = take(5);
    fill_named_slot(
        weights,
        &["value_head_b", "value_head.bias"],
        &mut slab[r],
        None,
        0,
    );

    let r = take(FINN_POLICY_DIM * d);
    fill_named_slot(
        weights,
        &[
            "policy_from_w",
            "policy_head.from_proj.weight",
            "policy_head",
            "policy.from.w",
        ],
        &mut slab[r],
        None,
        0,
    );

    let r = take(FINN_POLICY_DIM * d);
    fill_named_slot(
        weights,
        &[
            "policy_to_w",
            "policy_head.to_proj.weight",
            "policy.to.w",
            "policy_head",
        ],
        &mut slab[r],
        None,
        0,
    );

    let r = take(3 * FINN_POLICY_DIM);
    fill_named_slot(
        weights,
        &["policy_promo_w", "policy_head.underpromo_proj.weight"],
        &mut slab[r],
        None,
        0,
    );

    let groups = [
        ("prelude", spec.n_prelude),
        ("loop", spec.n_loop_layers),
        ("coda", spec.n_coda),
    ];
    for (prefix, count) in groups {
        for i in 0..count {
            let ln1_a = format!("{prefix}.{i}.ln1_gamma");
            let ln1_b = format!("{prefix}.{i}.norm_attn.weight");
            let r = take(d);
            fill_named_slot(weights, &[&ln1_a, &ln1_b], &mut slab[r], None, F16_ONE_BITS);

            let qkv_a = format!("{prefix}.{i}.qkv_w");
            let qkv_b = format!("{prefix}.{i}.mha.qkv");
            let qkv_c = format!("{prefix}.{i}.attn.qkv.weight");
            let r = take(3 * d * d);
            let found_qkv = fill_named_slot(weights, &[&qkv_a, &qkv_b, &qkv_c], &mut slab[r.clone()], None, 0);
            if !found_qkv {
                let q_name = format!("{prefix}.{i}.mha.q_w");
                let k_name = format!("{prefix}.{i}.mha.k_w");
                let v_name = format!("{prefix}.{i}.mha.v_w");
                let dd = d * d;
                fill_named_slot(weights, &[&q_name], &mut slab[r.start..r.start + dd], None, 0);
                fill_named_slot(
                    weights,
                    &[&k_name],
                    &mut slab[r.start + dd..r.start + 2 * dd],
                    None,
                    0,
                );
                fill_named_slot(
                    weights,
                    &[&v_name],
                    &mut slab[r.start + 2 * dd..r.end],
                    None,
                    0,
                );
            }

            let out_a = format!("{prefix}.{i}.out_w");
            let out_b = format!("{prefix}.{i}.mha.out_w");
            let out_c = format!("{prefix}.{i}.attn.out_proj.weight");
            let r = take(d * d);
            fill_named_slot(weights, &[&out_a, &out_b, &out_c], &mut slab[r], None, 0);

            let sc_a = format!("{prefix}.{i}.smol_compress");
            let sc_b = format!("{prefix}.{i}.smolgen.compress");
            let sc_c = format!("{prefix}.{i}.attn.smolgen_compress.weight");
            let r = take(d * 32);
            fill_named_slot(
                weights,
                &[&sc_a, &sc_b, &sc_c],
                &mut slab[r],
                Some((d, 32)),
                0,
            );

            let s1_a = format!("{prefix}.{i}.smol_fc1");
            let s1_b = format!("{prefix}.{i}.smolgen.dense1_w");
            let s1_c = format!("{prefix}.{i}.attn.smolgen_fc1.weight");
            let r = take(sh * crate::BOARD_SQUARES * 32);
            fill_named_slot(weights, &[&s1_a, &s1_b, &s1_c], &mut slab[r], None, 0);

            let s2_a = format!("{prefix}.{i}.smol_fc2");
            let s2_b = format!("{prefix}.{i}.smolgen.dense2_w");
            let s2_c = format!("{prefix}.{i}.attn.smolgen_fc2.weight");
            let r = take(h * sg * sh);
            fill_named_slot(weights, &[&s2_a, &s2_b, &s2_c], &mut slab[r], None, 0);

            let ln2_a = format!("{prefix}.{i}.ln2_gamma");
            let ln2_b = format!("{prefix}.{i}.norm_ffn.weight");
            let r = take(d);
            fill_named_slot(weights, &[&ln2_a, &ln2_b], &mut slab[r], None, F16_ONE_BITS);

            let fg_a = format!("{prefix}.{i}.ffn_gate");
            let fg_b = format!("{prefix}.{i}.ffn.dense1_w");
            let fg_c = format!("{prefix}.{i}.w_gate.weight");
            let r = take(ff * d);
            fill_named_slot(weights, &[&fg_a, &fg_b, &fg_c], &mut slab[r], None, 0);

            let fu_a = format!("{prefix}.{i}.ffn_up");
            let fu_b = format!("{prefix}.{i}.w_up.weight");
            let r = take(ff * d);
            fill_named_slot(weights, &[&fu_a, &fu_b], &mut slab[r], None, 0);

            let fd_a = format!("{prefix}.{i}.ffn_down");
            let fd_b = format!("{prefix}.{i}.ffn.dense2_w");
            let fd_c = format!("{prefix}.{i}.w_down.weight");
            let r = take(d * ff);
            fill_named_slot(weights, &[&fd_a, &fd_b, &fd_c], &mut slab[r], None, 0);
        }
    }

    debug_assert_eq!(cur, total);
    slab
}
