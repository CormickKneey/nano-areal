pub mod api;
pub mod config;
pub mod model;
pub mod train;

pub use api::{
    EncodeRequest, EncodeResponse, JepaApi, JepaCheckpointMeta, JepaStatus, ScoreRequest, ScoreResponse,
    TrainStepRequest, ValueRequest, ValueResponse,
};
pub use config::{
    ActionInput, CandidateScore, DEFAULT_CAUSAL_PROB_FLOOR, DEFAULT_NORMALIZED_ENTROPY_THRESHOLD, EvalMetrics,
    JEPA_ACTION_CONT_DIM, JEPA_ACTION_OPS, JEPA_HUD_DIM, JepaActionOp, JepaConfig, JepaStepMetrics, JepaTransition,
    LossWeights, ScoreWeights, ValueEstimate,
};
pub use model::{
    ActionEncoder, DenseLayer, JepaEncoder, JepaOnline, JepaPredictor, JepaWorldModel, MlpHead, NormLayer, ResBlock,
};
pub use train::{JepaTrainer, compute_auroc, evaluate_model, load_transitions_jsonl};
