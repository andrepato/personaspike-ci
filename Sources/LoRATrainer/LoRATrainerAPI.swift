import Foundation

// Build 9 — LoRA training spike: public API of the LoRATrainer
// target. The MLX implementation compiles only when the package is
// built with PERSONASPIKE_WITH_MLX=1 (manifest define TRAINER_MLX,
// set by the Mac CI workflow — MLX cannot build under Linux xtool);
// otherwise `LoRATrainingEngine.isAvailable` is false and every call
// fails openly. The app UI keys off isAvailable, never off the tier.
//
// Design rule (André's direction): NO user-facing hyperparameters.
// The config is derived from image count alone, the caption is the
// trigger word alone, resolution is fixed at 512, batch is 1.

public struct TrainerConfig: Codable, Equatable, Sendable {
    public var rank: Int
    public var learningRate: Float
    public var totalSteps: Int
    public var batchSize: Int
    public var resolution: Int
    public var checkpointEvery: Int

    public init(rank: Int, learningRate: Float, totalSteps: Int, batchSize: Int,
                resolution: Int, checkpointEvery: Int) {
        self.rank = rank
        self.learningRate = learningRate
        self.totalSteps = totalSteps
        self.batchSize = batchSize
        self.resolution = resolution
        self.checkpointEvery = checkpointEvery
    }

    /// The derived recipe (hidden complexity — shown in the run log
    /// and BUILD-REPORT, never as UI controls):
    ///   rank 8 below 12 images, 16 at/above (more data supports and
    ///   needs the extra capacity);
    ///   steps = clamp(40 × images, 240, 600) — the standard
    ///   character-LoRA "≈100 views per image at batch 1, shortened
    ///   for an on-device spike" budget;
    ///   LR 1e-4 AdamW (weight decay 0), the kohya SD1.5 default;
    ///   checkpoint every 50 steps.
    public static func derive(imageCount: Int) -> TrainerConfig {
        let n = max(1, imageCount)
        return TrainerConfig(
            rank: n < 12 ? 8 : 16,
            learningRate: 1e-4,
            totalSteps: min(600, max(240, n * 40)),
            batchSize: 1,
            resolution: 512,
            checkpointEvery: 50)
    }
}

/// Honest training-memory arithmetic, same gate pattern as the
/// generation LoadPreflight: the need is computed from the actual
/// checkpoint's tensor bytes plus an activation model, and compared
/// against os_proc_available_memory. Training is expected to fit
/// only the 16 GB iPad tier; phones are refused here with numbers,
/// never left to die in jetsam.
public struct TrainingPreflight: Sendable {
    public var weightsBytes: Int64      // UNet fp16, exact tensor sum of the checkpoint
    public var activationBytes: Int64   // saved-for-backward activations, batch 1 @ 512
    public var trainableBytes: Int64    // LoRA params + grads + AdamW m/v (fp32)
    public var fixedBytes: Int64        // latents + context + runtime allowance
    public var safetyMarginBytes: Int64 // 15% of the subtotal
    public var needBytes: Int64
    public var availBytes: Int64
    public var fits: Bool { needBytes <= availBytes }

    public static func evaluate(unetBytes: Int64, loraParamCount: Int,
                                availBytes: Int64) -> TrainingPreflight {
        // Activation model (batch 1, latent 64×64, fp16): the UNet's
        // saved tensors for backward are dominated by the five
        // 64×64-resolution transformer blocks (self-attention
        // probabilities 8 heads × 4096 × 4096 × 2 B ≈ 268 MB each,
        // ×2 for softmax statistics) plus ResBlock feature maps at
        // 64²/32²/16²/8². Calibrated against the host MLX prototype's
        // measured peak (see .ps9-validation notes in BUILD-REPORT).
        let activations: Int64 = 3_300_000_000
        // LoRA A/B in fp32 + their gradients + AdamW first/second
        // moments = 4 fp32 copies of the parameter count.
        let trainable = Int64(loraParamCount) * 4 * 4
        let fixed: Int64 = 400_000_000  // latents, CLIP context, MLX/Metal pools
        let subtotal = unetBytes + activations + trainable + fixed
        let margin = subtotal * 15 / 100
        return TrainingPreflight(
            weightsBytes: unetBytes, activationBytes: activations,
            trainableBytes: trainable, fixedBytes: fixed,
            safetyMarginBytes: margin, needBytes: subtotal + margin,
            availBytes: availBytes)
    }
}

public struct TrainRequest: Sendable {
    public var modelPath: String        // Realistic Vision fp16 checkpoint (SD1.5)
    public var imagePaths: [String]     // training images (any size; center-crop 512)
    public var trigger: String          // the LoRA name; also the caption, verbatim
    public var config: TrainerConfig
    public var runDir: String           // checkpoints + export land here
    public var resumeCheckpoint: String? // ckpt-step{N}.safetensors to resume from

    public init(modelPath: String, imagePaths: [String], trigger: String,
                config: TrainerConfig, runDir: String, resumeCheckpoint: String? = nil) {
        self.modelPath = modelPath
        self.imagePaths = imagePaths
        self.trigger = trigger
        self.config = config
        self.runDir = runDir
        self.resumeCheckpoint = resumeCheckpoint
    }
}

public enum TrainOutcome: Sendable {
    case completed(finalLoss: Float, steps: Int, exportPath: String)
    case failed(String)
    case cancelled(step: Int)
}
