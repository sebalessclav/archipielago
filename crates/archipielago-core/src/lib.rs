//! Archipiélago core: CPU engine (`engine`), GPU-resident engine (`gpu_engine`), session state,
//! sampling, and the on-device LoRA trainers.
mod engine;
mod math;
mod sampler;
mod state;

pub use engine::ArchipielagoEngine;
pub use sampler::{GenerateStats, Sampler, SamplerConfig};
pub use state::{EngineState, LayerState, Scratch};

#[cfg(any(windows, unix))]
pub mod gpu_engine;
#[cfg(any(windows, unix))]
pub use gpu_engine::GpuResidentEngine;
#[cfg(any(windows, unix))]
pub mod gpu_hybrid_trainer;
#[cfg(any(windows, unix))]
pub use gpu_hybrid_trainer::GpuHybridTrainer;
#[cfg(any(windows, unix))]
pub mod gpu_trainer;
#[cfg(any(windows, unix))]
pub use gpu_trainer::GpuResidentTrainer;
#[cfg(any(windows, unix))]
pub mod gpu_lora_trainer;
#[cfg(any(windows, unix))]
pub use gpu_lora_trainer::GpuLoraTrainer;

pub mod trainer;
pub use trainer::{NativeTrainer, TrainConfig, TrainStepStats};
