//! Stage cache for raw Level 2 AI outputs so tweaking `CLAHE / CAS` post-processing
//! never re-runs the neural network.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use upscaler_core::{ImageFrame, RoiRect};

/// Default memory cap for the raw AI stage cache (256 MB).
pub const DEFAULT_STAGE_CACHE_LIMIT_BYTES: u64 = 256 * 1024 * 1024;

/// Cache key uniquely identifying a raw neural network output frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageCacheKey {
    pub frame_hash: u64,
    pub model_id: String,
    pub target_width: u32,
    pub target_height: u32,
    pub roi: Option<RoiRect>,
}

impl Hash for StageCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.frame_hash.hash(state);
        self.model_id.hash(state);
        self.target_width.hash(state);
        self.target_height.hash(state);
        self.roi
            .map(|r| (r.x, r.y, r.width, r.height))
            .hash(state);
    }
}

/// Fast deterministic 64-bit content hash over an `ImageFrame`'s dimensions and RGBA8 pixels.
pub fn compute_frame_hash(frame: &ImageFrame) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;

    let mut hash = FNV_OFFSET;
    let mix_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(FNV_PRIME);
    };

    mix_u64(&mut hash, ((frame.width as u64) << 32) | (frame.height as u64));
    mix_u64(&mut hash, frame.has_alpha as u64);

    let (chunks, rem) = frame.data.as_chunks::<8>();
    for chunk in chunks {
        mix_u64(&mut hash, u64::from_le_bytes(*chunk));
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        mix_u64(&mut hash, tail);
    }

    hash
}

struct CacheInner {
    entries: HashMap<StageCacheKey, ImageFrame>,
    order: VecDeque<StageCacheKey>,
    used_bytes: u64,
}

/// Bounded FIFO/LRU cache of raw AI-upscaled frames keyed by `(frame_hash, model_id, scale, roi)`.
pub struct AiStageCache {
    limit_bytes: u64,
    inner: RwLock<CacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl AiStageCache {
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes: limit_bytes.max(1024 * 1024),
            inner: RwLock::new(CacheInner {
                entries: HashMap::new(),
                order: VecDeque::new(),
                used_bytes: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Look up a cached raw AI output frame.
    pub fn get(&self, key: &StageCacheKey) -> Option<ImageFrame> {
        let guard = self.inner.read();
        if let Some(frame) = guard.entries.get(key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(frame.clone())
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Insert a raw AI output frame into the cache, evicting oldest entries if over budget.
    pub fn insert(&self, key: StageCacheKey, frame: ImageFrame) {
        let entry_bytes = frame.byte_len() as u64;
        if entry_bytes > self.limit_bytes {
            // Single frame larger than entire cache budget; skip caching to respect memory limit.
            return;
        }

        let mut guard = self.inner.write();

        if let Some(prev) = guard.entries.remove(&key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.byte_len() as u64);
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
        }

        while guard.used_bytes.saturating_add(entry_bytes) > self.limit_bytes {
            let Some(oldest) = guard.order.pop_front() else {
                break;
            };
            if let Some(evicted) = guard.entries.remove(&oldest) {
                guard.used_bytes = guard.used_bytes.saturating_sub(evicted.byte_len() as u64);
            }
        }

        guard.used_bytes = guard.used_bytes.saturating_add(entry_bytes);
        guard.order.push_back(key.clone());
        guard.entries.insert(key, frame);
    }

    /// Drop all cached frames and release their memory immediately.
    pub fn clear(&self) {
        let mut guard = self.inner.write();
        guard.entries.clear();
        guard.order.clear();
        guard.used_bytes = 0;
    }

    /// Total pixel buffer bytes currently retained in the cache.
    pub fn memory_bytes(&self) -> u64 {
        self.inner.read().used_bytes
    }

    pub fn len(&self) -> usize {
        self.inner.read().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }
}

impl Default for AiStageCache {
    fn default() -> Self {
        Self::new(DEFAULT_STAGE_CACHE_LIMIT_BYTES)
    }
}
