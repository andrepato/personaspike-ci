import CryptoKit
import Foundation
#if canImport(UIKit)
import UIKit
#endif

enum Arm: String, CaseIterable, Sendable {
    case foreground, pip, bgContinued
    var label: String {
        switch self {
        case .foreground: return "A · Foreground"
        case .pip: return "B · PiP preview"
        case .bgContinued: return "C · BGContinued"
        }
    }
}

/// Persisted run state — the checkpoint that lets a killed or
/// suspended run resume at the next image/step boundary.
struct RunCheckpoint: Codable, Sendable {
    var personaID: String
    var instruction: String
    var arm: String
    var seed: Int
    var plan: PersonaPlan?
    var currentImageKind: String?
    var currentStep: Int = 0
    var totalSteps: Int = 20
    var completedKinds: [String] = []
    var status: String = "running"   // running | complete | failed | stopped
    var startedAt: Date = Date()
    var updatedAt: Date = Date()
}

/// Drives the whole persona creation: LLM plan → image set, under
/// the selected background arm, checkpointing as it goes.
final class Orchestrator: ObservableObject, @unchecked Sendable {
    static let shared = Orchestrator()

    // UI-facing state (published on main).
    @Published var stageText: String = "Idle"
    @Published var progressFraction: Double = 0
    @Published var progressDetail: String = ""
    @Published var elapsedText: String = ""
    @Published var isRunning = false
    @Published var plan: PersonaPlan?
    @Published var diffLines: [String] = []
    @Published var gallery: [String: URL] = [:]   // kind → PNG file
    @Published var lastError: String?
    @Published var resumable: RunCheckpoint?

    private let queue = DispatchQueue(label: "personaspike.orchestrator")
    private let llama = LlamaEngine()
    private var stopRequested = false
    private var checkpoint: RunCheckpoint?
    private var runStartedAt: Date?
    private var elapsedTimer: Timer?
    #if canImport(UIKit)
    private var bgTaskID: UIBackgroundTaskIdentifier = .invalid
    #endif

    // Arm C hooks (set by BGContinuedManager's handler). Build 6:
    // behind a lock — the handler, the expiration handler and the
    // orchestrator queue all touch this, and markStopped must be
    // able to nil it so a late report/complete can't reach a task
    // that already finished.
    private let bgTaskLock = NSLock()
    private var bgTaskStorage: BGContinuedTaskBox?
    var bgContinuedTask: BGContinuedTaskBox? {
        get { bgTaskLock.withLock { bgTaskStorage } }
        set { bgTaskLock.withLock { bgTaskStorage = newValue } }
    }
    /// Build 6: when a stage refused to run (preflight), the exact
    /// refusal for the UI — fail() uses it instead of a generic line.
    private var lastRefusal: String?

    private init() { loadResumable() }

    // MARK: - Public entry points (called from the Generate tap)

    func start(instruction: String, arm: Arm) {
        guard !isRunning else { return }
        // Build 6: set synchronously (start/resume are main-thread
        // entry points) — the BG handler's "is a run active?" check
        // must never see a stale false in the async gap.
        isRunning = true
        lastRefusal = nil
        let trimmed = instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let personaID = UUID().uuidString.prefix(8).lowercased()
        let seed = Int.random(in: 1...2_000_000_000)
        var cp = RunCheckpoint(personaID: String(personaID), instruction: trimmed,
                               arm: arm.rawValue, seed: seed)
        cp.status = "running"
        checkpoint = cp
        plan = nil
        gallery = [:]
        diffLines = []
        beginRunUI(arm: arm)
        RunLog.shared.beginRun("persona \(cp.personaID) arm=\(arm.rawValue) seed=\(seed) instruction=\"\(trimmed)\"")
        armSetup(arm: arm)
        saveCheckpoint()
        queue.async { [weak self] in self?.executeRun() }
    }

    func resume() {
        guard !isRunning, let cp = resumable ?? checkpoint, cp.status != "complete" else { return }
        isRunning = true   // build 6: synchronous, see start()
        lastRefusal = nil
        checkpoint = cp
        plan = cp.plan
        gallery = galleryFromDisk(personaID: cp.personaID, kinds: cp.completedKinds)
        let arm = Arm(rawValue: cp.arm) ?? .foreground
        beginRunUI(arm: arm)
        RunLog.shared.beginRun("RESUME persona \(cp.personaID) arm=\(cp.arm) completed=\(cp.completedKinds)")
        armSetup(arm: arm)
        queue.async { [weak self] in self?.executeRun() }
    }

    func revise(change: String) {
        guard !isRunning, let current = plan ?? checkpoint?.plan, let cp = checkpoint else { return }
        isRunning = true
        stageText = "Revising persona…"
        // Build 4: revise runs previously had no RUN START header, so
        // their memory lines had no run context in the log.
        RunLog.shared.beginRun("REVISE persona \(cp.personaID) change=\"\(change)\"")
        queue.async { [weak self] in
            guard let self else { return }
            defer { DispatchQueue.main.async { self.isRunning = false } }
            guard let revised = self.askLLMForPlan(system: PersonaPrompts.system,
                                                   user: PersonaPrompts.reviseUser(plan: current, change: change)) else {
                self.fail(self.lastRefusal ?? "The text model did not return a valid revised plan.")
                return
            }
            let diff = PersonaPlan.diff(from: current, to: revised)
            let affected = PersonaPlan.affectedKinds(from: current, to: revised)
            RunLog.shared.log("REVISE: \(diff.count) changes; affected images: \(affected)")
            var newCP = cp
            newCP.plan = revised
            newCP.completedKinds = newCP.completedKinds.filter { !affected.contains($0) }
            newCP.status = "running"
            self.checkpoint = newCP
            self.saveCheckpoint()
            DispatchQueue.main.async {
                self.plan = revised
                self.diffLines = diff
                self.gallery = self.galleryFromDisk(personaID: cp.personaID, kinds: newCP.completedKinds)
            }
            self.executeRun()
        }
    }

    func stop() {
        stopRequested = true
        SDEngine.shared.cancel()
        llama.abort()
        RunLog.shared.log("STOP requested by user")
    }

    // MARK: - Run execution (orchestrator queue)

    private func executeRun() {
        guard var cp = checkpoint else { return }
        stopRequested = false
        let tier = DeviceTier.current()

        // Stage 1: plan (LLM).
        if cp.plan == nil {
            setStage("Writing persona…", fraction: 0.02, detail: "Text model is designing the persona")
            guard let newPlan = askLLMForPlan(system: PersonaPrompts.system,
                                              user: PersonaPrompts.createUser(instruction: cp.instruction)) else {
                fail(lastRefusal ?? "The text model did not return a valid persona plan. See the run log.")
                finishRunUI()
                return
            }
            cp.plan = newPlan
            checkpoint = cp
            saveCheckpoint()
            DispatchQueue.main.async { self.plan = newPlan }
            RunLog.shared.log("PLAN OK: \(newPlan.name), \(newPlan.age)")
        }
        guard let plan = cp.plan else { finishRunUI(); return }

        // Free the text model's memory before the image model loads.
        llama.unload()

        // Stage 2: images, in plan order, skipping completed ones.
        let imageModel = tier.imageModel
        let vaePath: String? = (imageModel.fileName == ModelCatalog.realisticVision.fileName)
            ? AppFiles.modelURL(ModelCatalog.sdVAE).path : nil
        let isXL = imageModel.fileName == ModelCatalog.juggernautXL.fileName
        let width = isXL ? 832 : 512
        let height = isXL ? 1216 : 768

        // Image-stage preflight — the same gate discipline as the
        // LLM gate (build 6), with build 7's DERIVED peak for the
        // optimised path (see LoadPreflight.imageNeed): staged
        // residency + flash attention + per-tier precision. On a
        // device whose headroom can't hold the derived peak, the
        // run refuses HERE, openly, with the numbers — it never
        // enters sd_ctx_create to die the way build 5 died inside
        // the LLM load.
        let policy = tier.imagePolicy
        let imageNeed = LoadPreflight.imageNeed(model: imageModel,
                                                quantizeUNet: policy.quantizeUNet)
        let imageAvail = LoadPreflight.avail()
        RunLog.shared.log("IMAGE PREFLIGHT \(imageModel.fileName) need=\(LoadPreflight.fmt(imageNeed)) avail=\(LoadPreflight.fmt(imageAvail))")
        // Build 11 correction (Claude review §2.6): with only
        // diffusion_flash_attn set, the engine resolves CLIP/VAE
        // flash attention to OFF, not probed Auto — Builds 8–10
        // logged "auto" here, which was wrong.
        RunLog.shared.log("IMAGE CONFIG tier=\(tier.rawValue) backend=\(policy.backend) wtype=\(policy.wtype ?? "keep") rules=\(policy.tensorTypeRules ?? "none") diffusion_flash_attn=\(policy.flashAttn ? "on" : "off") clip_vae_flash_attn=off vae_tile=\(policy.vaeTileSize)px")
        // Build 11 DIAG: dual-ggml fingerprints from BOTH targets,
        // the residency env var the LLM stage may have set (Codex
        // review), and whether this process ever loaded the LLM
        // (Claude C9 — decides the carried-state hypothesis).
        RunLog.shared.log("DIAG ggml csdiffusion: \(SDEngine.ggmlDiag())")
        RunLog.shared.log("DIAG ggml cllama: \(LlamaEngine.ggmlDiag())")
        RunLog.shared.log("DIAG env GGML_METAL_NO_RESIDENCY=\(ProcessInfo.processInfo.environment["GGML_METAL_NO_RESIDENCY"] ?? "unset") llm_loads_this_process=\(LlamaEngine.loadsSinceLaunch)")
        RunLog.shared.mem("image-stage-start (LLM unloaded)")
        RunLog.shared.syncDiagnostic()
        guard imageNeed <= imageAvail else {
            RunLog.shared.log("IMAGE PREFLIGHT REFUSED need=\(LoadPreflight.fmt(imageNeed)) avail=\(LoadPreflight.fmt(imageAvail))")
            lastRefusal = "Not enough memory headroom for the image model on this device (need \(LoadPreflight.fmt(imageNeed)), available \(LoadPreflight.fmt(imageAvail))). The persona plan was saved — see the run log."
            fail(lastRefusal!)
            finishRunUI()
            return
        }

        for (index, image) in plan.images.enumerated() {
            if stopRequested { markStopped(); finishRunUI(); return }
            if cp.completedKinds.contains(image.kind) { continue }
            cp.currentImageKind = image.kind
            cp.currentStep = 0
            checkpoint = cp
            saveCheckpoint()
            setStage("Image \(index + 1) of \(plan.images.count) — \(image.kind)",
                     fraction: Double(index) / Double(plan.images.count),
                     detail: "Step 0/\(cp.totalSteps)")
            RunLog.shared.log("IMAGE START: \(image.kind) \(width)×\(height) steps=\(cp.totalSteps) seed=\(cp.seed) prompt=\"\(image.prompt)\"")
            // Build 11 DIAG: the app-side prompt fingerprint — the
            // same hashes are logged by the wrapper (SDW PROMPT) and
            // the DGL prompt op (ENC prompt op), so any layer that
            // alters the bytes is identifiable.
            RunLog.shared.log("DIAG prompt kind=\(image.kind) pos_bytes=\(image.prompt.utf8.count) pos_scalars=\(image.prompt.unicodeScalars.count) pos_sha256=\(Self.sha256Hex(image.prompt)) pos_has_nul=\(image.prompt.unicodeScalars.contains(where: { $0.value == 0 })) neg_bytes=\(plan.negativePrompt.utf8.count) neg_sha256=\(Self.sha256Hex(plan.negativePrompt))")
            RunLog.shared.syncDiagnostic()

            var request = SDRequest(modelPath: AppFiles.modelURL(imageModel).path,
                                    vaePath: vaePath,
                                    prompt: image.prompt,
                                    negativePrompt: plan.negativePrompt,
                                    width: width, height: height,
                                    steps: cp.totalSteps, seed: cp.seed, cfgScale: 7.0,
                                    backend: policy.backend, wtype: policy.wtype,
                                    tensorTypeRules: policy.tensorTypeRules,
                                    flashAttn: policy.flashAttn,
                                    vaeTileSize: policy.vaeTileSize)
            // Build 9: apply the selected trained LoRA — only to
            // Realistic Vision generations (an SD1.5 LoRA cannot
            // load into the SDXL model on the full tier).
            if imageModel.fileName == ModelCatalog.realisticVision.fileName,
               let active = LoRASelection.shared.activeLoRA() {
                request.loraPath = active.path
                request.loraStrength = active.strength
                RunLog.shared.log("LORA APPLIED name=\(active.name) strength=\(active.strength) path=\(active.path)")
            }
            let imageIndex = index
            let personaID = cp.personaID
            let totalSteps = cp.totalSteps
            let imageKind = image.kind
            let planName = plan.name
            let imageCount = plan.images.count
            let result = SDEngine.shared.generate(request, onProgress: { [weak self] step, steps in
                guard let self else { return }
                if var current = self.checkpoint {
                    current.currentStep = step
                    self.checkpoint = current
                    self.saveCheckpoint()
                }
                let overall = (Double(imageIndex) + Double(step) / Double(max(steps, 1))) / Double(imageCount)
                self.setStage("Image \(imageIndex + 1) of \(imageCount) — \(imageKind)",
                              fraction: 0.05 + 0.95 * overall,
                              detail: "Step \(step)/\(steps)")
                self.bgContinuedTask?.report(fraction: overall, subtitle: "Image \(imageIndex + 1) of \(imageCount), step \(step)/\(steps)")
                RunLog.shared.log("STEP \(imageKind) \(step)/\(steps)")
                RunLog.shared.sampleMemory()
            }, onPreview: { [weak self] rgb, w, h, step in
                guard let self else { return }
                self.publishPreview(rgb: rgb, width: w, height: h,
                                    caption: "\(planName) · \(imageKind) · step \(step)/\(totalSteps)")
                // Save per-step preview for the log/gallery evidence.
                if let png = Self.pngData(rgb: rgb, width: w, height: h) {
                    let url = AppFiles.personaDir(personaID).appendingPathComponent("preview-\(imageKind)-step\(step).png")
                    try? png.write(to: url)
                }
            }, onLogLine: { line in
                // Build 7 sub-stage breadcrumbs: the engine's log
                // stream (component loads, residency plan, sampling,
                // VAE decode) lands in the run log verbatim; memory
                // is sampled at stage-ish lines so the image-stage
                // peak is measured, not estimated. Per-step samples
                // already ride the progress callback above.
                RunLog.shared.log(line)
                let lower = line.lowercased()
                if lower.contains("load") || lower.contains("condition")
                    || lower.contains("vae") || lower.contains("decod")
                    || lower.contains("residency") || lower.contains("plan")
                    || lower.contains("sdw") {
                    RunLog.shared.sampleMemory()
                }
            })
            RunLog.shared.syncDiagnostic()
            RunLog.shared.mem("image-after \(imageKind)")

            switch result {
            case .success(let output):
                guard let png = Self.pngData(rgb: output.rgb, width: output.width, height: output.height) else {
                    fail("Could not encode the generated PNG for \(image.kind).")
                    finishRunUI()
                    return
                }
                let url = AppFiles.personaDir(cp.personaID).appendingPathComponent("\(image.kind).png")
                do {
                    try png.write(to: url)
                } catch {
                    fail("Could not save \(image.kind).png: \(error.localizedDescription)")
                    finishRunUI()
                    return
                }
                cp.completedKinds.append(image.kind)
                cp.currentStep = cp.totalSteps
                checkpoint = cp
                saveCheckpoint()
                RunLog.shared.log("IMAGE DONE: \(image.kind) → \(url.lastPathComponent)")
                DispatchQueue.main.async { self.gallery[image.kind] = url }
            case .failure(let error):
                if stopRequested { markStopped() } else {
                    cp.status = "failed"
                    checkpoint = cp
                    saveCheckpoint()
                    // Build 11 (Claude §3.1): a per-persona failure
                    // bundle that survives even if the run log is
                    // never shared — error text + the log tail.
                    let diagText = "PersonaSpike diagnostics — persona \(cp.personaID), image \(image.kind)\n"
                        + "error: \(error.localizedDescription)\n"
                        + "diagnostic file: \(RunLog.shared.currentDiagnosticURL?.lastPathComponent ?? "none")\n\n"
                        + "--- last log lines ---\n"
                        + RunLog.shared.recentLines().joined(separator: "\n")
                        + "\n"
                    try? diagText.write(to: AppFiles.personaDir(cp.personaID).appendingPathComponent("diagnostics.txt"),
                                        atomically: true, encoding: .utf8)
                    RunLog.shared.log("DIAG diagnostics.txt written for persona \(cp.personaID)")
                    fail("Image \(image.kind) failed: \(error.localizedDescription)")
                }
                finishRunUI()
                return
            }
        }

        RunLog.shared.mem("image-stage-done")
        RunLog.shared.log("IMAGE STAGE PEAK: \(LoadPreflight.fmt(RunLog.shared.peakMemoryBytes)) (run peak footprint; compare IMAGE PREFLIGHT need=\(LoadPreflight.fmt(imageNeed)))")

        cp.status = "complete"
        cp.currentImageKind = nil
        checkpoint = cp
        saveCheckpoint()
        setStage("Persona complete", fraction: 1.0, detail: plan.name)
        RunLog.shared.endRun("persona \(cp.personaID) COMPLETE (\(plan.images.count) images)")
        bgContinuedTask?.complete(success: true)
        bgContinuedTask = nil
        armTeardown()
        finishRunUI()
    }

    private func askLLMForPlan(system: String, user: String) -> PersonaPlan? {
        let tier = DeviceTier.current()
        let model = tier.textModel
        guard AppFiles.isDownloaded(model) else {
            RunLog.shared.log("LLM: text model not downloaded")
            return nil
        }
        if !llama.isLoaded {
            // Context/ubatch come from the tier (build 4: phone tier
            // 3072/256 — KV 306→230 MiB, logits term ~297→148 MiB;
            // build 6: compact tier 2560/256 with a CPU load).
            let ctx = tier.ctx
            let ubatch = tier.ubatch
            // Build 6 PRE-LOAD GATE (review synthesis fix 1): build 5
            // died INSIDE llama_wrapper_init on a 4 GB device —
            // headroom 2.44 GB vs the 4B's full load need — and every
            // build-4 protection sat after load and never ran. So:
            // compute the need first (model + KV + compute + margin,
            // LoadPreflight), and if it doesn't fit, REFUSE OPENLY
            // here. llama.load is never entered on a refusal.
            let need = LoadPreflight.llmNeed(model: model, ctx: ctx, ubatch: tier.ubatchForNeed)
            let preAvail = LoadPreflight.avail()
            RunLog.shared.log("LLM PREFLIGHT tier=\(tier.rawValue) model=\(model.fileName) need=\(LoadPreflight.fmt(need)) avail=\(LoadPreflight.fmt(preAvail))")
            guard tier != .unsupported, need <= preAvail else {
                RunLog.shared.log("LLM PREFLIGHT REFUSED need=\(LoadPreflight.fmt(need)) avail=\(LoadPreflight.fmt(preAvail))")
                lastRefusal = tier == .unsupported
                    ? "This device doesn't have enough memory headroom for any on-device text model (smallest need \(LoadPreflight.fmt(need)), available \(LoadPreflight.fmt(preAvail))). See the run log."
                    : "Not enough memory headroom to load the text model on this device (need \(LoadPreflight.fmt(need)), available \(LoadPreflight.fmt(preAvail))). See the run log."
                return nil
            }
            RunLog.shared.mem("LLM LOAD START \(model.fileName) ctx=\(ctx) ubatch=\(ubatch == 0 ? 512 : ubatch) cpuOnly=\(tier.cpuOnlyLoad)")
            guard llama.load(path: AppFiles.modelURL(model).path, contextSize: ctx, ubatch: ubatch, cpuOnly: tier.cpuOnlyLoad) else {
                RunLog.shared.log("LLM: load FAILED")
                return nil
            }
            RunLog.shared.log("LLM: loaded, metal=\(llama.usesMetal), kv=\(llama.kvIsQ8 ? "q8_0" : "F16 FALLBACK")")
            RunLog.shared.mem("LLM LOAD DONE")
            // Headroom gate: everything except the compute buffer's
            // first touch is now committed. If we're already within
            // ~350 MB of the jetsam limit, fail openly (checkpoint
            // keeps the run resumable) instead of dying at prefill.
            let avail = os_proc_available_memory()
            if avail < 350 * 1024 * 1024 {
                RunLog.shared.log("LLM: ABORT before generation — only \(AppFiles.formatBytes(Int64(avail))) headroom after load")
                llama.unload()
                RunLog.shared.mem("LLM UNLOADED (headroom gate)")
                return nil
            }
        }
        // Build 6: arm C hears about the text stage too — token
        // counts mapped into the 0–5% band, so the system progress
        // UI moves (and the task isn't left silent) during the
        // 1–2 min plan generation. Previously report() was only
        // ever called from the SD progress closure.
        let tokenProgress: @Sendable (Int) -> Void = { [weak self] count in
            let fraction = 0.02 + 0.03 * min(1.0, Double(count) / 1280.0)
            self?.bgContinuedTask?.report(fraction: fraction, subtitle: "Writing persona… \(count) tokens")
        }
        // Qwen3 (non-2507 8B) defaults to thinking mode; /no_think keeps
        // the reply a bare JSON object. Harmless on the 2507 4B.
        RunLog.shared.mem("GEN START (prefill next)")
        let outcome = llama.generate(messages: [
            ChatMessage(role: "system", content: system),
            ChatMessage(role: "user", content: user + " /no_think"),
        ], maxTokens: 1280, onTokenProgress: tokenProgress) { _ in }
        logGenerationEnd("LLM", outcome)
        RunLog.shared.mem("GEN END")
        if let plan = PersonaPlanParser.parse(outcome.text) { return plan }
        // Build 4: a repair pass is a SECOND full generation inside
        // the same memory-critical window — only run it when the
        // first pass ended cleanly (EOG/token cap with text to fix).
        // On a decode error, abort, or low-memory stop the context
        // may be poisoned: unload it and fail openly instead.
        let cleanEnd = outcome.code >= 0 && !outcome.lowMemoryStop
            && (outcome.endReason == "EOG" || outcome.endReason == "MAX_TOKENS"
                || outcome.endReason == "CALLBACK" || outcome.endReason == "CTX_FULL")
        guard cleanEnd, !stopRequested else {
            RunLog.shared.log("LLM: no repair (code=\(outcome.code), reason=\(outcome.endReason), stop=\(stopRequested)) — unloading model")
            llama.unload()
            return nil
        }
        // One repair attempt: hand the raw text back and demand JSON
        // only. Truncated: the full first output as prompt + a fresh
        // 1280 tokens must stay inside the phone tier's 3072 ctx.
        let raw = String(outcome.text.prefix(6000))
        RunLog.shared.mem("GEN START (repair pass)")
        let repair = llama.generate(messages: [
            ChatMessage(role: "system", content: system),
            ChatMessage(role: "user", content: "Rewrite the following as ONE valid JSON object in the required shape, nothing else:\n\(raw) /no_think"),
        ], maxTokens: 1280, onTokenProgress: tokenProgress) { _ in }
        logGenerationEnd("LLM REPAIR", repair)
        RunLog.shared.mem("GEN END (repair)")
        if repair.code < 0 || repair.lowMemoryStop {
            llama.unload()
        }
        return PersonaPlanParser.parse(repair.text)
    }

    /// Build 4: one summary line per generation — the evidence a
    /// re-test is judged by (end reason, stage timings, rates,
    /// memory low-water mark, actual context/ubatch/KV in force).
    private func logGenerationEnd(_ tag: String, _ o: GenerationOutcome) {
        let tps = o.genMs > 0 ? Double(o.nGenerated) / (o.genMs / 1000) : 0
        RunLog.shared.log(
            "\(tag) END reason=\(o.endReason) code=\(o.code) decodeRc=\(o.decodeRc) "
            + "prompt=\(o.nPromptTokens) tok in \(String(format: "%.2f", o.promptMs / 1000))s | "
            + "gen=\(o.nGenerated) tok in \(String(format: "%.2f", o.genMs / 1000))s (\(String(format: "%.1f", tps)) tok/s) | "
            + "firstToken=\(String(format: "%.0f", o.firstTokenMs))ms chars=\(o.text.count) "
            + "minAvail=\(o.minAvailBytes >= 0 ? AppFiles.formatBytes(o.minAvailBytes) : "?") "
            + "n_ctx=\(o.nCtx) n_ubatch=\(o.nUbatch) thermal=\(RunLog.thermalName(ProcessInfo.processInfo.thermalState))")
    }

    // MARK: - Arms

    private func armSetup(arm: Arm) {
        switch arm {
        case .foreground:
            #if canImport(UIKit)
            DispatchQueue.main.async {
                // Build-3 fix: the build-2 expiration handler only
                // logged — iOS kills an app whose handler doesn't end
                // the task. Now: log, stop the run (checkpoint is
                // already on disk), and end the task properly.
                var taskID: UIBackgroundTaskIdentifier = .invalid
                taskID = UIApplication.shared.beginBackgroundTask(withName: "PersonaSpike generation") {
                    RunLog.shared.log("ARM A: background grace EXPIRED — stopping run and ending task")
                    self.stop()
                    if taskID != .invalid {
                        UIApplication.shared.endBackgroundTask(taskID)
                    }
                }
                self.bgTaskID = taskID
            }
            #endif
        case .pip:
            PiPPreviewController.shared.start()
        case .bgContinued:
            // Submission itself happens synchronously in the tap
            // handler (ContentView) via BGContinuedManager.submit —
            // its BG SUBMIT / BG SUBMIT OK / BG SUBMIT FAILED lines
            // are the submission record; here we only note the arm.
            RunLog.shared.log("ARM C: BGContinued arm selected (submission attempted in tap handler)")
        }
    }

    private func armTeardown() {
        PiPPreviewController.shared.stop()
        #if canImport(UIKit)
        if bgTaskID != .invalid {
            UIApplication.shared.endBackgroundTask(bgTaskID)
            bgTaskID = .invalid
        }
        #endif
    }

    // MARK: - UI plumbing

    private func beginRunUI(arm: Arm) {
        DispatchQueue.main.async {
            self.isRunning = true
            self.lastError = nil
            self.stageText = "Starting (\(arm.label))…"
            self.progressFraction = 0
            self.runStartedAt = Date()
            self.elapsedTimer?.invalidate()
            self.elapsedTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                guard let self, let start = self.runStartedAt else { return }
                let s = Int(Date().timeIntervalSince(start))
                self.elapsedText = String(format: "%d:%02d", s / 60, s % 60)
            }
        }
    }

    private func finishRunUI() {
        DispatchQueue.main.async {
            self.isRunning = false
            self.elapsedTimer?.invalidate()
            self.loadResumable()
        }
    }

    private func setStage(_ stage: String, fraction: Double, detail: String) {
        DispatchQueue.main.async {
            self.stageText = stage
            self.progressFraction = fraction
            self.progressDetail = detail
        }
        PiPPreviewController.shared.setStageText(stage)
    }

    private func fail(_ message: String) {
        // Build 4: never leave a possibly poisoned ~3 GB model
        // resident on a failure path — unload is a no-op when the
        // text stage already freed it (image-stage failures).
        llama.unload()
        // Build 6 (synthesis H8): a failure must SAY so in the
        // checkpoint. Builds ≤5 left status="running" on text-stage
        // failures, so the launch-time "PREVIOUS RUN DIED" signal
        // fired for clean failures too and couldn't be trusted to
        // mean a kill. Now "running" at launch means exactly one
        // thing: the previous process died mid-run.
        if var cp = checkpoint, cp.status == "running" {
            cp.status = "failed"
            checkpoint = cp
            saveCheckpoint()
        }
        RunLog.shared.log("FAIL: \(message)")
        RunLog.shared.endRun("FAILED: \(message)")
        bgContinuedTask?.complete(success: false)
        bgContinuedTask = nil
        armTeardown()
        DispatchQueue.main.async { self.lastError = message }
    }

    private func markStopped() {
        if var cp = checkpoint {
            cp.status = "stopped"
            checkpoint = cp
            saveCheckpoint()
        }
        RunLog.shared.endRun("STOPPED by user (checkpoint kept)")
        bgContinuedTask?.complete(success: false)
        bgContinuedTask = nil   // build 6: no late reports to a finished task
        armTeardown()
    }

    private func publishPreview(rgb: Data, width: Int, height: Int, caption: String) {
        PiPPreviewController.shared.pushFrame(rgb: rgb, width: width, height: height, caption: caption)
        DispatchQueue.main.async {
            OrchestratorPreview.shared.imageData = rgb
            OrchestratorPreview.shared.width = width
            OrchestratorPreview.shared.height = height
        }
    }

    // MARK: - Checkpoint persistence

    private func checkpointURL(_ personaID: String) -> URL {
        AppFiles.personaDir(personaID).appendingPathComponent("run.json")
    }

    private func saveCheckpoint() {
        guard let cp = checkpoint else { return }
        var copy = cp
        copy.updatedAt = Date()
        if let data = try? JSONEncoder().encode(copy) {
            try? data.write(to: checkpointURL(cp.personaID), options: .atomic)
        }
    }

    private func loadResumable() {
        // Most recently updated persona dir with an unfinished run.
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: AppFiles.personasDir,
                                                     includingPropertiesForKeys: [.contentModificationDateKey]) else { return }
        var best: RunCheckpoint?
        for dir in dirs {
            let url = dir.appendingPathComponent("run.json")
            if let data = try? Data(contentsOf: url),
               let cp = try? JSONDecoder().decode(RunCheckpoint.self, from: data),
               cp.status != "complete" {
                if best == nil || cp.updatedAt > best!.updatedAt { best = cp }
            }
        }
        // Build 4: a checkpoint still "running" with no plan at
        // launch means the previous process died inside the text
        // stage — say so in the new run's log, it's the cheapest
        // crash evidence there is. Build 6: only for status
        // "running" — fail() now writes "failed" truthfully, so
        // this signal means a kill, not a clean failure.
        if let best, best.plan == nil, best.status == "running" {
            RunLog.shared.log("PREVIOUS RUN DIED IN TEXT STAGE: persona \(best.personaID) arm=\(best.arm) status=\(best.status), no plan was saved")
        }
        DispatchQueue.main.async {
            self.resumable = best
            if let best, self.checkpoint == nil {
                self.checkpoint = best
                self.plan = best.plan
                self.gallery = self.galleryFromDisk(personaID: best.personaID, kinds: best.completedKinds)
            }
        }
    }

    private func galleryFromDisk(personaID: String, kinds: [String]) -> [String: URL] {
        var result: [String: URL] = [:]
        for kind in kinds {
            let url = AppFiles.personaDir(personaID).appendingPathComponent("\(kind).png")
            if FileManager.default.fileExists(atPath: url.path) { result[kind] = url }
        }
        return result
    }

    // MARK: - Image encoding

    /// Build 11: SHA-256 hex of a string's UTF-8 bytes (prompt
    /// fingerprints that must match across the app/wrapper/engine).
    static func sha256Hex(_ s: String) -> String {
        SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    static func pngData(rgb: Data, width: Int, height: Int) -> Data? {
        #if canImport(UIKit)
        guard rgb.count == width * height * 3 else { return nil }
        // Expand RGB → RGBA for CGImage.
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        rgb.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            let s = src.bindMemory(to: UInt8.self)
            for i in 0..<(width * height) {
                rgba[i * 4] = s[i * 3]
                rgba[i * 4 + 1] = s[i * 3 + 1]
                rgba[i * 4 + 2] = s[i * 3 + 2]
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(width: width, height: height, bitsPerComponent: 8,
                               bitsPerPixel: 32, bytesPerRow: width * 4,
                               space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                               provider: provider, decode: nil,
                               shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cg).pngData()
        #else
        return nil
        #endif
    }
}

/// Latest preview frame for the inline UI (kept off the orchestrator
/// to avoid republishing the whole object per step).
final class OrchestratorPreview: ObservableObject, @unchecked Sendable {
    static let shared = OrchestratorPreview()
    @Published var imageData: Data?
    @Published var width: Int = 0
    @Published var height: Int = 0
}
