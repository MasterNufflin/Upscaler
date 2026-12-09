use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use sysinfo::{MemoryRefreshKind, RefreshKind, System};
use upscaler_core::{ModelLifecycle, Result, UpscalerError};

/// Default idle auto-unload threshold (> 2 minutes) from PLAN.md Section 2.1.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

const BYTES_PER_GB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Heavy model tier subject to mutual eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveModelTier {
    Level2Onnx,
    Level3Diffusion,
}

/// Report returned by `ModelLifecycleManager::prepare_for_tier`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictionReport {
    pub target_tier: ActiveModelTier,
    pub evicted_tiers: Vec<ActiveModelTier>,
    pub freed_bytes: u64,
}

/// Point-in-time memory snapshot across system RAM and managed AI engines.
#[derive(Debug, Clone, PartialEq)]
pub struct MemorySnapshot {
    pub total_ram_gb: f32,
    pub available_ram_gb: f32,
    pub safe_budget_gb: f32,
    pub level2_active_bytes: u64,
    pub level3_active_bytes: u64,
    pub total_active_bytes: u64,
    pub active_tier: Option<ActiveModelTier>,
}

struct RegisteredEngine {
    tier: ActiveModelTier,
    name: String,
    engine: Arc<dyn ModelLifecycle>,
}

struct LifecycleState {
    engines: Vec<RegisteredEngine>,
    active_tier: Option<ActiveModelTier>,
    last_activity: Instant,
}

/// Detect real system memory `(total_ram_gb, available_ram_gb)` via `sysinfo`.
pub fn detect_system_memory_gb() -> (f32, f32) {
    let sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    let total_gb = (sys.total_memory() as f64 / BYTES_PER_GB) as f32;
    let avail_gb = (sys.available_memory() as f64 / BYTES_PER_GB) as f32;
    (total_gb.max(1.0), avail_gb.max(0.0))
}

/// Compute a safe application RAM budget from total physical RAM.
///
/// Matches PLAN.md Section 2.1:
/// - On a 16 GB MacBook Air M4, macOS + browser use ~4.5–6 GB, so the safe ceiling is `<= 9.0 GB`.
/// - On smaller systems (8 GB), leaves headroom for OS (`<= 3.5 GB`).
/// - On larger systems (24+ GB), reserves ~6.5 GB for OS and caps at 65% of RAM.
pub fn compute_safe_memory_budget_gb(total_ram_gb: f32) -> f32 {
    if total_ram_gb <= 8.5 {
        (total_ram_gb - 4.5).clamp(2.0, 3.5)
    } else if total_ram_gb <= 16.5 {
        // Strictly <= 9.0 GB on 16 GB MacBook Air M4 to avoid SSD swap pressure.
        (total_ram_gb - 7.0).clamp(4.0, 9.0)
    } else {
        let reserved = total_ram_gb - 6.5;
        reserved.min(total_ram_gb * 0.70).max(9.0)
    }
}

/// Enforces the 16 GB RAM budget by mutually evicting Level 2 (ONNX) vs Level 3 (Diffusion)
/// engines before switching tiers, checking memory budget limits, and auto-unloading
/// idle heavy models after > 2 minutes.
pub struct ModelLifecycleManager {
    total_ram_gb: f32,
    safe_budget_gb: f32,
    idle_timeout: Duration,
    state: Mutex<LifecycleState>,
}

impl ModelLifecycleManager {
    /// Create a manager initialized with real system RAM detected via `sysinfo`.
    pub fn new() -> Self {
        let (total_ram_gb, _) = detect_system_memory_gb();
        Self::with_ram_gb(total_ram_gb)
    }

    /// Create a manager with an explicit total RAM size (useful for deterministic testing).
    pub fn with_ram_gb(total_ram_gb: f32) -> Self {
        let safe_budget_gb = compute_safe_memory_budget_gb(total_ram_gb);
        Self {
            total_ram_gb,
            safe_budget_gb,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            state: Mutex::new(LifecycleState {
                engines: Vec::new(),
                active_tier: None,
                last_activity: Instant::now(),
            }),
        }
    }

    /// Override the idle auto-unload timeout (default: 120 seconds).
    pub fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.idle_timeout = timeout;
        self
    }

    pub fn total_ram_gb(&self) -> f32 {
        self.total_ram_gb
    }

    pub fn safe_budget_gb(&self) -> f32 {
        self.safe_budget_gb
    }

    pub fn safe_budget_bytes(&self) -> u64 {
        (self.safe_budget_gb as f64 * BYTES_PER_GB) as u64
    }

    pub fn idle_timeout(&self) -> Duration {
        self.idle_timeout
    }

    /// Register a Level 2 or Level 3 engine managed by this lifecycle controller.
    pub fn register_engine(
        &self,
        tier: ActiveModelTier,
        name: impl Into<String>,
        engine: Arc<dyn ModelLifecycle>,
    ) {
        let mut st = self.state.lock();
        st.engines.push(RegisteredEngine {
            tier,
            name: name.into(),
            engine,
        });
    }

    /// Record activity to reset the idle auto-unload timer.
    pub fn touch(&self) {
        self.state.lock().last_activity = Instant::now();
    }

    /// Prepare memory for loading/running `target_tier`.
    ///
    /// Mutually evicts all registered engines belonging to the opposite tier BEFORE loading
    /// the requested tier (e.g., evicts Level 2 ONNX before loading Level 3 Diffusion, and vice versa),
    /// and validates `estimated_bytes` against the safe memory budget.
    pub fn prepare_for_tier(
        &self,
        target_tier: ActiveModelTier,
        estimated_bytes: u64,
    ) -> Result<EvictionReport> {
        let budget_bytes = self.safe_budget_bytes();
        if estimated_bytes > budget_bytes {
            return Err(UpscalerError::OutOfMemory(format!(
                "Requested model ({:.2} GB) exceeds safe memory budget ({:.2} GB on {:.1} GB RAM)",
                estimated_bytes as f64 / BYTES_PER_GB,
                self.safe_budget_gb,
                self.total_ram_gb
            )));
        }

        // Collect opposite-tier engines to unload outside the lock to prevent deadlocks.
        let to_evict: Vec<(ActiveModelTier, String, Arc<dyn ModelLifecycle>)> = {
            let mut st = self.state.lock();
            st.last_activity = Instant::now();
            st.engines
                .iter()
                .filter(|entry| entry.tier != target_tier)
                .map(|entry| (entry.tier, entry.name.clone(), entry.engine.clone()))
                .collect()
        };

        let mut evicted_tiers = Vec::new();
        let mut freed_bytes = 0u64;

        for (tier, name, engine) in to_evict {
            let before = engine.active_memory_bytes();
            if before > 0 {
                tracing::info!(
                    "Mutually evicting {:?} engine '{}' ({:.1} MB) before activating {:?}",
                    tier,
                    name,
                    before as f64 / (1024.0 * 1024.0),
                    target_tier
                );
                engine.unload();
                freed_bytes = freed_bytes.saturating_add(before);
                if !evicted_tiers.contains(&tier) {
                    evicted_tiers.push(tier);
                }
            }
        }

        self.state.lock().active_tier = Some(target_tier);

        Ok(EvictionReport {
            target_tier,
            evicted_tiers,
            freed_bytes,
        })
    }

    /// Check if the manager has been idle longer than `idle_timeout`.
    /// If so, unloads heavy Level 3 diffusion models (and any active models exceeding budget)
    /// and returns the list of evicted tiers.
    pub fn check_idle_eviction(&self) -> Vec<ActiveModelTier> {
        let to_unload: Vec<(ActiveModelTier, String, Arc<dyn ModelLifecycle>)> = {
            let st = self.state.lock();
            if st.last_activity.elapsed() < self.idle_timeout {
                return Vec::new();
            }
            st.engines
                .iter()
                .filter(|e| e.tier == ActiveModelTier::Level3Diffusion)
                .map(|e| (e.tier, e.name.clone(), e.engine.clone()))
                .collect()
        };

        let mut evicted = Vec::new();
        for (tier, name, engine) in to_unload {
            let bytes = engine.active_memory_bytes();
            if bytes > 0 {
                tracing::info!(
                    "Auto-unloading idle {:?} engine '{}' after {:?} inactivity ({:.1} MB freed)",
                    tier,
                    name,
                    self.idle_timeout,
                    bytes as f64 / (1024.0 * 1024.0)
                );
                engine.unload();
                if !evicted.contains(&tier) {
                    evicted.push(tier);
                }
            }
        }

        if !evicted.is_empty() {
            let mut st = self.state.lock();
            if st.active_tier == Some(ActiveModelTier::Level3Diffusion) {
                st.active_tier = None;
            }
        }

        evicted
    }

    /// Force-unload every registered Level 2 and Level 3 engine immediately (e.g. after a batch finishes).
    pub fn unload_all(&self) -> u64 {
        let engines: Vec<Arc<dyn ModelLifecycle>> = {
            let mut st = self.state.lock();
            st.active_tier = None;
            st.engines.iter().map(|e| e.engine.clone()).collect()
        };

        let mut freed = 0u64;
        for engine in engines {
            let bytes = engine.active_memory_bytes();
            if bytes > 0 {
                engine.unload();
                freed = freed.saturating_add(bytes);
            }
        }
        freed
    }

    /// Spawn a background tokio task that periodically checks idle timeout and auto-unloads
    /// heavy Level 3 models after > 2 minutes of inactivity.
    pub fn spawn_idle_watchdog(
        manager: Arc<Self>,
        poll_interval: Duration,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(poll_interval);
            loop {
                interval.tick().await;
                let _ = manager.check_idle_eviction();
            }
        })
    }

    /// Snapshot current system and engine memory usage.
    pub fn memory_snapshot(&self) -> MemorySnapshot {
        let (_, avail_gb) = detect_system_memory_gb();
        let (engines, active_tier) = {
            let st = self.state.lock();
            let list: Vec<(ActiveModelTier, Arc<dyn ModelLifecycle>)> = st
                .engines
                .iter()
                .map(|e| (e.tier, e.engine.clone()))
                .collect();
            (list, st.active_tier)
        };

        let mut level2_active_bytes = 0u64;
        let mut level3_active_bytes = 0u64;
        for (tier, engine) in engines {
            match tier {
                ActiveModelTier::Level2Onnx => {
                    level2_active_bytes = level2_active_bytes.saturating_add(engine.active_memory_bytes());
                }
                ActiveModelTier::Level3Diffusion => {
                    level3_active_bytes = level3_active_bytes.saturating_add(engine.active_memory_bytes());
                }
            }
        }

        MemorySnapshot {
            total_ram_gb: self.total_ram_gb,
            available_ram_gb: avail_gb,
            safe_budget_gb: self.safe_budget_gb,
            level2_active_bytes,
            level3_active_bytes,
            total_active_bytes: level2_active_bytes.saturating_add(level3_active_bytes),
            active_tier,
        }
    }
}

impl Default for ModelLifecycleManager {
    fn default() -> Self {
        Self::new()
    }
}
