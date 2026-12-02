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
