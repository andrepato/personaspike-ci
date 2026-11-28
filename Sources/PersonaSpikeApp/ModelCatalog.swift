import Foundation

/// The verified model catalogue. Every file: exact size + SHA-256
/// checked against its source repo on 2026-11-26 (see SPIKE.md).
/// Downloads are verified against these hashes regardless of source.
enum ModelCatalog {

    struct ModelFile: Identifiable, Sendable {
        var id: String { fileName }
        let fileName: String
        /// Path inside the HF repo, used to build both source URLs.
        let repoPath: String
        let size: Int64
        let sha256: String
        let label: String
    }

    // MARK: Text models

    /// 8B tier — unsloth/Qwen3-8B-GGUF. NOTE: no "Qwen3-8B-Instruct-2507"
    /// exists (the 2507 refresh was 4B/30B/235B only); this is the
    /// original Qwen3-8B instruct GGUF, the brief's intended model class.
    static let text8B = ModelFile(
        fileName: "Qwen3-8B-Q4_K_M.gguf",
        repoPath: "unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        size: 5_027_784_512,
        sha256: "120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4",
        label: "Text model · Qwen3-8B Q4_K_M (iPad tier)")

    /// Phone tier (build 6, André's direction 2026-11-27) —
    /// Qwen2.5-3B-Instruct from Qwen's official GGUF repo. Replaces
    /// the Qwen3-4B-Instruct-2507 that builds 2–5 shipped: the app
    /// never completed a working run on the 4B (build 5 died inside
    /// its load), and the 3B's load footprint is far smaller —
    /// 2.10 GB file (vs 2.50 GB) and only 19,584 B/token of KV
    /// (36 layers but just 2 KV heads, vs 78,336). Size + SHA-256
    /// verified against the source repo's LFS metadata on
    /// 2026-11-27 (HF blobs API; X-Linked-Size and X-Linked-ETag
    /// agree). NOTE: there is no Qwen3-3B — the 3B Qwen is the
    /// Qwen2.5 generation.
    static let text3B = ModelFile(
        fileName: "qwen2.5-3b-instruct-q4_k_m.gguf",
        repoPath: "Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        size: 2_104_932_768,
        sha256: "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
        label: "Text model · Qwen2.5-3B-Instruct Q4_K_M (iPhone tier)")

    /// Compact tier (build 6) — for 4 GB devices, whose headroom
    /// cannot fit the 4B (build 5 died inside its load on the
    /// iPhone 13: 2.44 GB headroom vs a 2.33 GiB model + KV +
    /// compute). Size + SHA-256 verified against the source repo's
    /// LFS metadata on 2026-11-27 (HF blobs API; X-Linked-Size and
    /// X-Linked-ETag agree).
    static let textCompact = ModelFile(
        fileName: "Qwen3-1.7B-Q4_K_M.gguf",
        repoPath: "unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        size: 1_107_409_472,
        sha256: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        label: "Text model · Qwen3-1.7B Q4_K_M (compact tier)")

    // MARK: Image models

    /// Best quality — Juggernaut XL v9 (SDXL, baked VAE).
    static let juggernautXL = ModelFile(
        fileName: "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
        repoPath: "RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
        size: 7_105_348_188,
        sha256: "c9e3e68f89b8e38689e1097d4be4573cf308de4e3fd044c64ca697bdb4aa8bca",
        label: "Image model · Juggernaut XL v9 — Best quality (iPad)")

    /// Fast tier — Realistic Vision V6.0 fp16, noVAE variant.
    static let realisticVision = ModelFile(
        fileName: "Realistic_Vision_V6.0_NV_B1_fp16.safetensors",
        repoPath: "SG161222/Realistic_Vision_V6.0_B1_noVAE/resolve/main/Realistic_Vision_V6.0_NV_B1_fp16.safetensors",
        size: 2_132_625_894,
        sha256: "c48bfd159cd7a6507b128685e963c398fa72399cefafaf603781df50ce836cc7",
        label: "Image model · Realistic Vision V6.0 — Fast (iPhone)")

    /// VAE required by the noVAE fast tier (sd.cpp --vae equivalent).
    static let sdVAE = ModelFile(
        fileName: "sd-vae-ft-mse.safetensors",
        repoPath: "stabilityai/sd-vae-ft-mse/resolve/main/diffusion_pytorch_model.safetensors",
        size: 334_643_276,
        sha256: "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
        label: "VAE · sd-vae-ft-mse (for the Fast tier)")

    static let all: [ModelFile] = [text8B, text3B, textCompact, juggernautXL, realisticVision, sdVAE]

    static func file(named name: String) -> ModelFile? {
        all.first { $0.fileName == name }
    }
}

/// Build 6: the load-memory arithmetic every tier decision and every
/// load gate uses — one formula, stated once, so a refusal always
/// quotes the same numbers a reviewer can recompute.
///
/// LLM need = model file bytes
///          + KV bytes (Q8_0: layers × kvHeads × headDim × 2 × 1.0625
///            per token, head_dim 128 and vocab 151,936 throughout —
///            78,336 B/token for the Qwen3-8B (36 layers × 8 KV
///            heads), 19,584 B/token for the Qwen2.5-3B (36 layers
///            but only 2 KV heads), 60,928 B/token for the
///            Qwen3-1.7B (28 layers × 8 KV heads))
///          + compute buffer's logits term (ubatch × vocab × 4 B)
///          + 100 MB activation allowance
///          + 300 MB safety margin.
/// Compared against os_proc_available_memory — the app's remaining
/// headroom before jetsam, which already excludes the app's current
/// footprint.
enum LoadPreflight {
    static let vocabTokens: Int64 = 151_936
    static let activationAllowance: Int64 = 100 * 1024 * 1024
    static let safetyMargin: Int64 = 300 * 1024 * 1024

    static func kvBytesPerToken(_ model: ModelCatalog.ModelFile) -> Int64 {
        switch model.fileName {
        case ModelCatalog.textCompact.fileName: return 60_928  // Qwen3-1.7B: 28 layers × 8 KV heads
        case ModelCatalog.text3B.fileName: return 19_584       // Qwen2.5-3B: 36 layers × 2 KV heads
        default: return 78_336                                 // Qwen3-8B: 36 layers × 8 KV heads
        }
    }

    static func llmNeed(model: ModelCatalog.ModelFile, ctx: Int32, ubatch: Int32) -> Int64 {
        model.size
            + kvBytesPerToken(model) * Int64(ctx)
            + Int64(ubatch) * vocabTokens * 4
            + activationAllowance + safetyMargin
    }

    /// Image-stage need (build 7 derivation, CORRECTED in build 8
    /// from the engine's own measurements): the DERIVED peak of the
    /// optimised path, replacing build 6's static "whole file +
    /// 0.5–1 GB activations" figure (3.31 GB for RV — the number
    /// that refused the iPhone 13):
    ///
    ///   peak = UNet segment (as the engine actually prepares it)
    ///        + conditioning segment (staging-overlap allowance)
    ///        + sampling workspace + 300 MB margin (same as LLM gate)
    ///
    /// MEASURED segment sizes — host run of this exact vendored
    /// engine + the catalogue Realistic Vision file, 2026-11-27; the
    /// numbers are the engine's own capacity-log requests
    /// (model_manager.cpp): fp16 segment 1,719,929,632 B; with the
    /// compact tier's Q8_0 tensor-type rules, 1,468,678,432 B.
    ///
    /// Build 7's first formula assumed the Q8_0 rules convert the
    /// WHOLE UNet (859,520,964 params × 34/32 B = 913 MB). They do
    /// not: tensor_should_be_converted skips any tensor whose
    /// fastest dimension is not a multiple of the Q8_0 block size
    /// (32) — every conv weight (ne[0] = kernel width 1 or 3) stays
    /// fp16 and only the attention/FFN linears quantise. The
    /// measured segment above is the honest term.
    ///
    /// The conditioning term (CLIP, exact safetensors header sum
    /// 246,121,576 B) stays as a staging-overlap allowance: the
    /// engine frees the CLIP params buffer before sampling (its log:
    /// "free params buffer … 196 tensors", "DGL unloaded idle
    /// text_encoder"), but a freed ggml block is not guaranteed to
    /// leave the process footprint before the UNet segment lands.
    /// The decode phase is NOT the peak and carries no term: it
    /// runs after the UNet phase ends, and the external VAE
    /// (167 MB) + tiled-decode workspace sit inside workspace +
    /// margin. Workspace is the ggml graph-allocator arena with
    /// flash attention ON: the QK^T score matrix is never
    /// materialised (at 512×768 it would be ~1.13 GiB fp16,
    /// ~2.25 GiB with a softmax copy — the non-flash path could
    /// not fit a 4 GB phone at all). RV workspace 200 MB.
    ///
    /// XL (cited param counts): UNet 2.57 B params fp16
    /// ≈ 5.134 GB; CLIP-L + CLIP-G ≈ 1.634 GB; workspace 300 MB.
    ///
    /// Results: compact (Q8_0 rules) ≈ 2.24 GB, standard (fp16)
    /// ≈ 2.49 GB, full (XL) ≈ 7.40 GB — against measured headroom
    /// of ~2.44 GB (4 GB phone), ~3.9 GB (6 GB phone), ~13 GB
    /// (iPad). The IMAGE STAGE PEAK footprint line in the run log
    /// is the on-device check of this derivation.
    static func imageNeed(model: ModelCatalog.ModelFile, quantizeUNet: Bool) -> Int64 {
        if model.fileName == ModelCatalog.juggernautXL.fileName {
            return 5_134_000_000 + 1_634_000_000
                + 314_572_800 + safetyMargin
        }
        let unet: Int64 = quantizeUNet ? 1_468_678_432 : 1_719_929_632
        return unet + 246_121_576 + 209_715_200 + safetyMargin
    }

    static func avail() -> Int64 { Int64(os_proc_available_memory()) }

    static func fmt(_ n: Int64) -> String { AppFiles.formatBytes(n) }
}

/// Device tier, decided by available memory headroom — never by a
/// hard-coded device name. Build 6: the tier is the largest text
/// model whose FULL load need (LoadPreflight arithmetic) fits the
/// headroom measured at launch, with an explicit floor per tier.
/// Builds ≤5 had two tiers and no floor: everything under 9 GB
/// headroom got the 2.5 GB 4B, including 4 GB devices whose
/// 2.44 GB headroom cannot hold it — build 5 died inside that load.
/// A device that fits nothing lands in .unsupported and every run
/// refuses openly with the numbers instead of dying in init.
enum DeviceTier: String, Sendable {
    case full        // 8B text + Juggernaut XL (iPad Pro 16 GB)
    case standard    // Qwen2.5-3B text + Realistic Vision (6 GB phones)
    case compact     // 1.7B text + Realistic Vision (4 GB phones)
    case unsupported // no text model fits this device's headroom

    /// Computed ONCE per launch (build-3 fix): live headroom changes
    /// as models load, so re-checking mid-run could flip the tier and
    /// point a run at a different model than it started with.
    static let cached: DeviceTier = {
        let avail = LoadPreflight.avail()
        for tier in [DeviceTier.full, .standard, .compact] {
            if LoadPreflight.llmNeed(model: tier.textModel, ctx: tier.ctx, ubatch: tier.ubatchForNeed) <= avail {
                return tier
            }
        }
        return .unsupported
    }()

    static func current() -> DeviceTier { cached }

    var textModel: ModelCatalog.ModelFile {
        switch self {
        case .full: return ModelCatalog.text8B
        case .standard: return ModelCatalog.text3B
        case .compact, .unsupported: return ModelCatalog.textCompact
        }
    }
    /// Context size for this tier's text model (KV is sized from it).
    var ctx: Int32 {
        switch self {
        case .full: return 4096
        case .standard: return 3072
        case .compact, .unsupported: return 2560
        }
    }
    /// Micro-batch cap for this tier (0 = wrapper default 512).
    var ubatch: Int32 {
        switch self {
        case .full: return 0
        case .standard, .compact, .unsupported: return 256
        }
    }
    /// Effective ubatch for the preflight arithmetic.
    var ubatchForNeed: Int32 { ubatch == 0 ? 512 : ubatch }
    /// Build 6 compact-tier load trial: the 1.7B loads on CPU with
    /// Metal residency sets disabled, so the load peak carries no
    /// Metal weight wiring (see LlamaEngine.load). The 6 GB and
    /// iPad tiers keep the Metal load unchanged.
    var cpuOnlyLoad: Bool { self == .compact || self == .unsupported }

    /// Build 7 image-stage policy — the Draw Things-class
    /// optimisation set, per tier (see SPIKE.md and
    /// DRAWTHINGS-RESEARCH.md):
    /// - full (iPad, 16 GB): everything on Metal, fp16, flash
    ///   attention, 512 px VAE tiles.
    /// - standard (6 GB): UNet on Metal; CLIP and VAE on CPU (the
    ///   once-only components stay off the GPU, staged like Draw
    ///   Things); fp16; flash attention; 384 px tiles. The wrapper
    ///   falls back to all-CPU if the Metal context fails to init.
    /// - compact (4 GB): all-CPU by design — no Metal shader-compile
    ///   transient and no Metal weight wiring against a ~2.4 GB
    ///   headroom (the build-5 LLM death was Metal load wiring);
    ///   the UNet is quantised to Q8_0 AT LOAD from the verified
    ///   fp16 file via the engine's tensor_type_rules (residency
    ///   1.72 GB → 0.91 GB, the GGUF playbook without a third-party
    ///   GGUF file); flash attention on; 256 px VAE tiles.
    struct ImagePolicy: Sendable {
        var backend: String
        var wtype: String?
        var tensorTypeRules: String?
        var flashAttn: Bool
        var vaeTileSize: Int
        var quantizeUNet: Bool
    }

    var imagePolicy: ImagePolicy {
        switch self {
        case .full:
            return ImagePolicy(backend: "metal", wtype: "f16",
                               tensorTypeRules: nil, flashAttn: true,
                               vaeTileSize: 512, quantizeUNet: false)
        case .standard:
            return ImagePolicy(backend: "clip:cpu,vae:cpu,diffusion:metal",
                               wtype: "f16", tensorTypeRules: nil,
                               flashAttn: true, vaeTileSize: 384,
                               quantizeUNet: false)
        case .compact, .unsupported:
            return ImagePolicy(backend: "cpu", wtype: "f16",
                               tensorTypeRules: "model\\.diffusion_model\\.=q8_0,^unet\\.=q8_0",
                               flashAttn: true, vaeTileSize: 256,
                               quantizeUNet: true)
        }
    }

    var imageModel: ModelCatalog.ModelFile {
        self == .full ? ModelCatalog.juggernautXL : ModelCatalog.realisticVision
    }
    /// Files a persona run needs on this tier.
    var requiredFiles: [ModelCatalog.ModelFile] {
        var files = [textModel, imageModel]
        if self != .full { files.append(ModelCatalog.sdVAE) }
        return files
    }
    /// Everything offered for download on this tier (both image
    /// tiers included so André can A/B them on the iPad).
    var offeredFiles: [ModelCatalog.ModelFile] {
        switch self {
        case .full:
            return [ModelCatalog.text8B, ModelCatalog.juggernautXL, ModelCatalog.realisticVision, ModelCatalog.sdVAE]
        case .standard:
            return [ModelCatalog.text3B, ModelCatalog.realisticVision, ModelCatalog.sdVAE]
        case .compact, .unsupported:
            return [ModelCatalog.textCompact, ModelCatalog.realisticVision, ModelCatalog.sdVAE]
        }
    }
    var label: String {
        switch self {
        case .full: return "iPad tier (8B text · Juggernaut XL)"
        case .standard: return "iPhone tier (Qwen2.5-3B text · Realistic Vision)"
        case .compact: return "Compact tier (1.7B text · Realistic Vision)"
        case .unsupported: return "Unsupported — no text model fits this device"
        }
    }
}

/// On-disk locations: Application Support/Models, Application
/// Support/Personas/<id>/, Documents/run-log.txt (shareable).
enum AppFiles {
    // Directories are created ONCE (build-3 fix): build 2 ran
    // createDirectory on every access, including several times per
    // SwiftUI render and per persist() call.
    static let supportDir: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]

    static let modelsDir: URL = {
        let d = supportDir.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        // Multi-GB model files must not eat the user's iCloud backup.
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var dir = d
        try? dir.setResourceValues(values)
        return d
    }()

    static func modelURL(_ file: ModelCatalog.ModelFile) -> URL {
        modelsDir.appendingPathComponent(file.fileName)
    }

    static let personasDir: URL = {
        let d = supportDir.appendingPathComponent("Personas", isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()
    static func personaDir(_ id: String) -> URL {
        let d = personasDir.appendingPathComponent(id, isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }
    static var runLogURL: URL { supportDir.appendingPathComponent("run-log.txt") }

    // Build 11: per-run diagnostic files (RunLog mirrors every line
    // of a run into one of these, never overwritten) + the bundled
    // ggml symbol-collision report, for the diagnostics archive.
    static let diagnosticsDir: URL = {
        let d = supportDir.appendingPathComponent("Diagnostics", isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()
    static var collisionReportURL: URL? {
        Bundle.main.url(forResource: "collision-report", withExtension: "txt")
    }

    // Build 9: LoRA training runs (source copies, checkpoints,
    // exports, A/B proof images).
    static let trainRunsDir: URL = {
        let d = supportDir.appendingPathComponent("TrainRuns", isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()
    static func trainRunDir(_ id: String) -> URL {
        let d = trainRunsDir.appendingPathComponent(id, isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    static func freeBytes() -> Int64 {
        let values = try? supportDir.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? -1
    }

    /// A file counts as downloaded only when its size matches AND a
    /// `.sha256` marker written after a successful streaming
    /// verification names the catalogue hash (build-3 fix: build 2
    /// trusted size alone, which is how a corrupt or partial file
    /// could pose as verified).
    static func isDownloaded(_ file: ModelCatalog.ModelFile) -> Bool {
        let url = modelURL(file)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int64, size == file.size else { return false }
        let marker = modelsDir.appendingPathComponent(file.fileName + ".sha256")
        guard let contents = try? String(contentsOf: marker, encoding: .utf8) else { return false }
        return contents.contains(file.sha256)
    }

    static func formatBytes(_ n: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
    }
}
