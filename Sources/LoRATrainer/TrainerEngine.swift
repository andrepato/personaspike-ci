#if TRAINER_MLX
import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXNN
import MLXRandom

// Build 9 — the training engine. Pipeline:
//   1. preflight gate (exact UNet bytes + activation model vs
//      os_proc_available_memory) — refuse openly, never jetsam.
//   2. precompute: CLIP embedding of the trigger caption (once),
//      VAE latents of every training image (once), then both frozen
//      encoders are released before the UNet loads.
//   3. UNet load under the SDWeightMap contract; LoRA A/B init
//      (A gaussian fp32, B zero — a fresh adapter IS the base model);
//      freeze everything, unfreeze only lora_a/lora_b.
//   4. AdamW loop (eps-prediction MSE on VAE latents, uniform
//      timesteps, linear beta schedule 0.00085→0.012), loss + peak
//      reported every step; checkpoint (LoRA + optimizer state +
//      step) every config.checkpointEvery steps and at the end.
//   5. export: standard kohya-dialect safetensors the vendored
//      sd.cpp LoRA loader consumes (lora_unet_*.lora_down/up.weight
//      + per-tensor alpha), verified on the host against the
//      engine's own name conversion.

/// Trainer-owned AdamW.
///
/// Why not MLXOptimizers.AdamW: in mlx-swift 0.32.3 the optimizer's
/// state lives in `OptimizerBase.stateStorage`, which is internal to
/// the MLXOptimizers module. The only public accessor is
/// `innerState()` — a flat, unkeyed [MLXArray] meant for eval — and
/// there is no public API to read state back per parameter or to
/// restore it into a fresh optimizer. The checkpoint/resume contract
/// here needs both, so the trainer carries its own AdamW state keyed
/// by flattened parameter path.
///
/// The math is MLXOptimizers.Adam's, in the exact configuration the
/// engine used (weightDecay 0, biasCorrection false):
///   m = b1*m + (1-b1)*g;  v = b2*v + (1-b2)*g^2
///   p -= lr * m / (sqrt(v) + eps)
/// (With biasCorrection off, Adam's per-parameter step counter does
/// not enter the update; it is still tracked for checkpoint fidelity.)
///
/// Checkpoint layout (ours, self-consistent save/load):
///   "opt/<param path>.m" and "opt/<param path>.v" per trainable
///   parameter, next to the LoRA tensors themselves.
final class TrainerAdamW {
    let learningRate: Float
    let betas: (Float, Float)
    let eps: Float
    private(set) var step = 0
    private var m: [String: MLXArray] = [:]
    private var v: [String: MLXArray] = [:]

    init(learningRate: Float, betas: (Float, Float) = (0.9, 0.999), eps: Float = 1e-8) {
        self.learningRate = learningRate
        self.betas = betas
        self.eps = eps
    }

    /// One AdamW step over the model's trainable parameters — the
    /// same call shape as MLXOptimizers' `Optimizer.update`.
    func update(model: SDUNet, gradients: ModuleParameters) {
        step += 1
        let grads = Dictionary(uniqueKeysWithValues: gradients.flattened())
        var updates: [String: MLXArray] = [:]
        for (key, param) in model.trainableParameters().flattened() {
            guard let g = grads[key] else { continue }
            let mNew = betas.0 * (m[key] ?? MLXArray.zeros(like: param)) + (1 - betas.0) * g
            let vNew = betas.1 * (v[key] ?? MLXArray.zeros(like: param)) + (1 - betas.1) * (g * g)
            m[key] = mNew
            v[key] = vNew
            updates[key] = param - learningRate * mNew / (sqrt(vNew) + eps)
        }
        // The non-verifying update is the same one OptimizerBase uses.
        model.update(parameters: ModuleParameters.unflattened(updates))
    }

    /// All state arrays, for eval.
    func stateArrays() -> [MLXArray] {
        Array(m.values) + Array(v.values)
    }

    /// Keyed state for the checkpoint file: "<param path>.m" / ".v".
    func flattenedState() -> [(String, MLXArray)] {
        var out: [(String, MLXArray)] = []
        for (k, arr) in m { out.append((k + ".m", arr)) }
        for (k, arr) in v { out.append((k + ".v", arr)) }
        return out
    }

    /// Restore state saved by `flattenedState()` (keys without the
    /// checkpoint file's "opt/" prefix).
    func restore(state: [String: MLXArray], step: Int) {
        var mm: [String: MLXArray] = [:]
        var vv: [String: MLXArray] = [:]
        for (k, arr) in state {
            if k.hasSuffix(".m") {
                mm[String(k.dropLast(2))] = arr
            } else if k.hasSuffix(".v") {
                vv[String(k.dropLast(2))] = arr
            }
        }
        m = mm
        v = vv
        self.step = step
    }
}

public final class LoRATrainingEngine: @unchecked Sendable {
    public var onLog: (@Sendable (String) -> Void)?
    public var onStep: (@Sendable (_ step: Int, _ total: Int, _ loss: Float, _ peakBytes: Int64) -> Void)?

    private let lock = NSLock()
    private var cancelledFlag = false
    public func cancel() { lock.lock(); cancelledFlag = true; lock.unlock() }
    private var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelledFlag }

    public init() {}

    public static var isAvailable: Bool { true }

    private func log(_ s: String) { onLog?(s) }

    // MARK: noise schedule (linear, 1000 steps — the SD1.5 schedule)
    static let abar: [Float] = {
        var out: [Float] = []
        var prod: Double = 1
        for i in 0 ..< 1000 {
            let beta = 0.00085 + (0.012 - 0.00085) * Double(i) / 999.0
            prod *= (1 - beta)
            out.append(Float(prod))
        }
        return out
    }()

    public func train(_ request: TrainRequest) -> TrainOutcome {
        let fm = FileManager.default
        do {
            try fm.createDirectory(atPath: request.runDir, withIntermediateDirectories: true)
        } catch {
            return .failed("cannot create run dir: \(error.localizedDescription)")
        }
        // --- load checkpoint tensors (lazy, CPU stream)
        let raw: [String: MLXArray]
        do {
            raw = try MLX.loadArrays(url: URL(fileURLWithPath: request.modelPath))
        } catch {
            return .failed("cannot read checkpoint: \(error.localizedDescription)")
        }
        let unetBytes = SDWeightMap.unetBytes(raw)
        // LoRA parameter count for the preflight (rank from config)
        let probe = SDUNet(rank: request.config.rank)
        let loraCount = probe.parameters().flattened()
            .filter { $0.0.hasSuffix(".lora_a") || $0.0.hasSuffix(".lora_b") }
            .reduce(0) { $0 + $1.1.size }
        let avail = Int64(os_proc_available_memory())
        let pre = TrainingPreflight.evaluate(unetBytes: unetBytes, loraParamCount: loraCount,
                                             availBytes: avail)
        log("TRAIN PREFLIGHT weights=\(pre.weightsBytes) act=\(pre.activationBytes) "
            + "trainable=\(pre.trainableBytes) fixed=\(pre.fixedBytes) margin=\(pre.safetyMarginBytes) "
            + "need=\(pre.needBytes) avail=\(pre.availBytes) fits=\(pre.fits)")
        guard pre.fits else {
            return .failed("training preflight refused: need \(pre.needBytes) bytes, "
                + "available \(pre.availBytes) (iPad-tier only at this model size)")
        }

        // --- tokenizer + CLIP embedding (once)
        let tokenizer: CLIPTokenizer
        do {
            tokenizer = try CLIPTokenizer.loadFromBundle()
        } catch {
            return .failed("CLIP merges unavailable in bundle (\(error)) — trainer cannot caption")
        }
        var context: MLXArray
        do {
            let clip = CLIPTextEncoder()
            try SDWeightMap.loadCLIP(raw, into: clip)
            context = clip(tokenizer.tokenize(request.trigger))
            eval(context)
            log("TRAIN CONTEXT trigger=\"\(request.trigger)\" emb=\(context.shape)")
        } catch {
            return .failed("CLIP load failed: \(error)")
        }

        // --- VAE latents (once per image), then encoders released
        var latents: [MLXArray] = []
        do {
            let vae = VAEEncoder()
            try SDWeightMap.loadVAE(raw, into: vae)
            for path in request.imagePaths {
                guard let img = Self.loadImage512(path) else {
                    return .failed("cannot decode training image \(path)")
                }
                let lat = vae(img)
                eval(lat)
                latents.append(lat)
                log("TRAIN LATENT \(latents.count)/\(request.imagePaths.count) shape=\(lat.shape)")
            }
        } catch {
            return .failed("VAE load failed: \(error)")
        }
        Memory.clearCache()

        // --- UNet + LoRA
        let unet = SDUNet(rank: request.config.rank)
        let sites: [LoRASite]
        do {
            sites = try SDWeightMap.loadUNet(raw, into: unet)
        } catch {
            return .failed("UNet load failed: \(error)")
        }
        log("TRAIN UNET loaded, \(sites.count) LoRA sites, rank \(request.config.rank)")

        // LoRA init: A ~ N(0, 1/fanIn), B = 0 (fp32), deterministic keys.
        var initParams: [String: MLXArray] = [:]
        for (i, site) in sites.enumerated() {
            let current = unet.parameters().flattened()
            let aShape = current.first { $0.0 == site.path + ".lora_a" }!.1.shape
            let bShape = current.first { $0.0 == site.path + ".lora_b" }!.1.shape
            let std = Float(1.0 / sqrt(Double(site.fanIn)))
            initParams[site.path + ".lora_a"] =
                MLXRandom.normal(aShape, key: MLXRandom.key(UInt64(10_000 + i))) * std
            initParams[site.path + ".lora_b"] = MLXArray.zeros(bShape, dtype: .float32)
        }
        do {
            try unet.update(parameters: ModuleParameters.unflattened(initParams),
                            verify: [.noUnusedKeys, .shapeMismatch])
        } catch {
            return .failed("LoRA init failed: \(error)")
        }
        unet.freeze()
        unet.unfreeze(keys: ["lora_a", "lora_b"])
        let trainable = unet.trainableParameters().flattened()
        guard trainable.count == sites.count * 2 else {
            return .failed("trainable set mismatch: \(trainable.count) vs \(sites.count * 2)")
        }
        eval(unet.parameters())

        let optimizer = TrainerAdamW(learningRate: request.config.learningRate,
                                     betas: (0.9, 0.999), eps: 1e-8)

        // --- resume
        var startStep = 0
        if let ckptPath = request.resumeCheckpoint {
            do {
                let (arrays, metadata) = try MLX.loadArraysAndMetadata(
                    url: URL(fileURLWithPath: ckptPath))
                var loraPart: [String: MLXArray] = [:]
                var optPart: [String: MLXArray] = [:]
                for (k, v) in arrays {
                    if k.hasPrefix("opt/") {
                        optPart[String(k.dropFirst(4))] = v
                    } else {
                        loraPart[k] = v
                    }
                }
                try unet.update(parameters: ModuleParameters.unflattened(loraPart),
                                verify: [.noUnusedKeys, .shapeMismatch])
                startStep = Int(metadata["step"] ?? "") ?? 0
                optimizer.restore(state: optPart, step: startStep)
                eval(unet.parameters())
                log("TRAIN RESUME from \(ckptPath) step=\(startStep)")
            } catch {
                return .failed("resume failed: \(error)")
            }
        }

        // --- training loop
        let total = request.config.totalSteps
        let runSeed: UInt64 = 424_242
        func lossFn(_ model: SDUNet, _ args: [MLXArray]) -> [MLXArray] {
            let (x0, tArr, noise, sqrtA, sqrtB) = (args[0], args[1], args[2], args[3], args[4])
            // noise arrives fp32 (the loss target); the noising itself
            // runs in the latent's dtype so the UNet sees one dtype.
            let xt = sqrtA * x0 + sqrtB * noise.asType(x0.dtype)
            let pred = model(xt, t: tArr, context: context)
            let diff = pred.asType(.float32) - noise
            return [(diff * diff).mean()]
        }
        let valueAndGradFn = valueAndGrad(model: unet, lossFn)
        var lastLoss: Float = 0
        var step = startStep
        while step < total {
            if isCancelled {
                saveCheckpoint(unet: unet, optimizer: optimizer, step: step,
                               request: request, sites: sites)
                return .cancelled(step: step)
            }
            step += 1
            let latent = latents[(step - 1) % latents.count]
            // deterministic per-step timestep + noise (resume-safe)
            let t = Int((step * 2654435761) % 1000)
            let noise = MLXRandom.normal(latent.shape, key: MLXRandom.key(runSeed &+ UInt64(step)))
            let abarT = Self.abar[t]
            let sqrtA = MLXArray([sqrt(abarT)]).reshaped(1, 1, 1, 1).asType(latent.dtype)
            let sqrtB = MLXArray([sqrt(1 - abarT)]).reshaped(1, 1, 1, 1).asType(latent.dtype)
            let tArr = MLXArray([Int32(t)])
            let (lossArr, grads) = valueAndGradFn(unet, [latent, tArr, noise, sqrtA, sqrtB])
            optimizer.update(model: unet, gradients: grads)
            eval(unet.parameters(), optimizer.stateArrays())
            lastLoss = lossArr[0].item(Float.self)
            let peak = Int64(Memory.peakMemory)
            onStep?(step, total, lastLoss, peak)
            if step % 10 == 0 || step == total {
                log("TRAIN STEP \(step)/\(total) loss=\(String(format: "%.4f", lastLoss)) peak=\(peak)")
            }
            if step % request.config.checkpointEvery == 0 || step == total {
                saveCheckpoint(unet: unet, optimizer: optimizer, step: step,
                               request: request, sites: sites)
            }
        }

        // --- export
        let exportPath = (request.runDir as NSString).appendingPathComponent("lora.safetensors")
        do {
            try Self.exportKohya(unet: unet, sites: sites, rank: request.config.rank,
                                 trigger: request.trigger, to: exportPath)
            log("TRAIN EXPORT \(exportPath)")
        } catch {
            return .failed("export failed: \(error)")
        }
        return .completed(finalLoss: lastLoss, steps: step, exportPath: exportPath)
    }

    private func saveCheckpoint(unet: SDUNet, optimizer: TrainerAdamW, step: Int,
                                request: TrainRequest, sites: [LoRASite]) {
        var arrays: [String: MLXArray] = [:]
        for (k, v) in unet.trainableParameters().flattened() { arrays[k] = v }
        for (k, v) in optimizer.flattenedState() { arrays["opt/" + k] = v }
        let path = (request.runDir as NSString)
            .appendingPathComponent("ckpt-step\(step).safetensors")
        do {
            try MLX.save(arrays: arrays,
                         metadata: ["step": "\(step)", "rank": "\(request.config.rank)",
                                    "trigger": request.trigger,
                                    "images": "\(request.imagePaths.count)"],
                         url: URL(fileURLWithPath: path))
            log("TRAIN CKPT step=\(step) path=\(path)")
        } catch {
            log("TRAIN CKPT FAILED step=\(step): \(error)")
        }
    }

    /// Standard kohya-dialect export (the dialect the vendored
    /// sd.cpp loader converts): per adapted module,
    ///   lora_unet_<ldm path, dots→underscores>.lora_down.weight
    ///   lora_unet_<...>.lora_up.weight,  <.alpha> = rank.
    /// Trainer A/B are stored [in, r]/[r, out] (linear) and
    /// [r, kH, kW, in]/[out, 1, 1, r] (conv, MLX layout); kohya
    /// wants down [r, in]/[r, in, kH, kW] and up [out, r]/[out, r, 1, 1].
    static func exportKohya(unet: SDUNet, sites: [LoRASite], rank: Int,
                            trigger: String, to path: String) throws {
        let params = Dictionary(uniqueKeysWithValues: unet.parameters().flattened())
        var out: [String: MLXArray] = [:]
        for site in sites {
            guard let a = params[site.path + ".lora_a"],
                  let b = params[site.path + ".lora_b"] else { continue }
            let key = "lora_unet_" + site.ldmPath.replacingOccurrences(of: ".", with: "_")
            let down: MLXArray
            let up: MLXArray
            if site.isConv {
                down = a.transposed(0, 3, 1, 2)  // [r, in, kH, kW]
                up = b.transposed(0, 3, 1, 2)    // [out, r, 1, 1]
            } else {
                down = a.transposed(1, 0)        // [r, in]
                up = b.transposed(1, 0)          // [out, r]
            }
            out[key + ".lora_down.weight"] = down.asType(.float16)
            out[key + ".lora_up.weight"] = up.asType(.float16)
            out[key + ".alpha"] = MLXArray(Float(rank))
        }
        try MLX.save(arrays: out,
                     metadata: ["format": "pt", "alpha": "\(Float(rank))",
                                "ps9_trigger": trigger, "ps9_rank": "\(rank)"],
                     url: URL(fileURLWithPath: path))
    }

    /// Decode an image file to [1, 512, 512, 3] fp16 in [-1, 1],
    /// center-cropped square (the app's training-image rule).
    static func loadImage512(_ path: String) -> MLXArray? {
        let url = URL(fileURLWithPath: path) as CFURL
        guard let src = CGImageSourceCreateWithURL(url, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        let side = min(img.width, img.height)
        let cropRect = CGRect(x: (img.width - side) / 2, y: (img.height - side) / 2,
                              width: side, height: side)
        guard let cropped = img.cropping(to: cropRect) else { return nil }
        let size = 512
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        guard let ctx = CGContext(data: &pixels, width: size, height: size,
                                  bitsPerComponent: 8, bytesPerRow: size * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: size, height: size))
        var floats = [Float](repeating: 0, count: size * size * 3)
        for i in 0 ..< (size * size) {
            floats[i * 3 + 0] = Float(pixels[i * 4 + 0]) / 127.5 - 1
            floats[i * 3 + 1] = Float(pixels[i * 4 + 1]) / 127.5 - 1
            floats[i * 3 + 2] = Float(pixels[i * 4 + 2]) / 127.5 - 1
        }
        return MLXArray(floats, [1, size, size, 3]).asType(.float16)
    }
}
#else
import Foundation

/// Stub used when the package is built without MLX (Linux xtool
/// shell builds): the trainer reports itself unavailable and the
/// app hides the Train UI behind that fact, openly.
public final class LoRATrainingEngine: @unchecked Sendable {
    public var onLog: (@Sendable (String) -> Void)?
    public var onStep: (@Sendable (_ step: Int, _ total: Int, _ loss: Float, _ peakBytes: Int64) -> Void)?
    public init() {}
    public static var isAvailable: Bool { false }
    public func cancel() {}
    public func train(_ request: TrainRequest) -> TrainOutcome {
        .failed("trainer not compiled in this build (PERSONASPIKE_WITH_MLX off)")
    }
}
#endif
