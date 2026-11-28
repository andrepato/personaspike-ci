import Foundation
#if canImport(UIKit)
import UIKit
#endif
import LoRATrainer

// Build 9 — app-side training coordination: run bookkeeping in the
// Orchestrator's checkpoint style (a Codable state file in the run
// folder, so a killed run is resumable at relaunch), the trained-
// LoRA registry, the generation LoRA selection (toggle + strength
// are the only two controls, per the design), and the A/B proof.
//
// Storage:
//   Application Support/TrainRuns/<runID>/ — source/ (copied
//   training images), train-state.json, ckpt-step*.safetensors,
//   lora.safetensors, manifest.json, ab-off.png / ab-on.png /
//   ab-compare.png.
//   Application Support/loras.json — the registry the LoRA list
//   and the generation toggle read.

struct TrainRunState: Codable, Sendable {
    var id: String
    var name: String            // becomes the trigger word
    var sourceDescription: String
    var imagePaths: [String]    // copies inside the run folder
    var config: TrainerConfig
    var status: String          // training | complete | failed | stopped
    var step: Int = 0
    var lastLoss: Float = 0
    var peakBytes: Int64 = 0
    var note: String = ""
    var startedAt: Date = Date()
    var updatedAt: Date = Date()
}

struct TrainedLoRA: Codable, Identifiable, Sendable {
    var id: String              // run id
    var name: String            // trigger word
    var filePath: String        // lora.safetensors in the run folder
    var runDir: String
    var finalLoss: Float
    var imageCount: Int
    var rank: Int
    var createdAt: Date
}

enum LoRARegistry {
    static var fileURL: URL { AppFiles.supportDir.appendingPathComponent("loras.json") }
    static func load() -> [TrainedLoRA] {
        guard let data = try? Data(contentsOf: fileURL),
              let list = try? JSONDecoder().decode([TrainedLoRA].self, from: data)
        else { return [] }
        return list.filter { FileManager.default.fileExists(atPath: $0.filePath) }
    }
    static func save(_ list: [TrainedLoRA]) {
        if let data = try? JSONEncoder().encode(list) {
            try? data.write(to: fileURL, options: .atomic)
        }
    }
    static func register(_ lora: TrainedLoRA) {
        var list = load()
        list.removeAll { $0.id == lora.id }
        list.append(lora)
        save(list)
    }
}

/// The generation-side LoRA choice: at most one LoRA, a toggle and
/// a strength — the only two controls in the design. Read by the
/// Orchestrator's image stage; applies ONLY to Realistic Vision
/// generations (an SD1.5 LoRA cannot load into the SDXL model).
final class LoRASelection: ObservableObject, @unchecked Sendable {
    static let shared = LoRASelection()
    @Published var selectedID: String? {
        didSet { UserDefaults.standard.set(selectedID, forKey: "lora.selectedID") }
    }
    @Published var strength: Double {
        didSet { UserDefaults.standard.set(strength, forKey: "lora.strength") }
    }
    private init() {
        selectedID = UserDefaults.standard.string(forKey: "lora.selectedID")
        let s = UserDefaults.standard.double(forKey: "lora.strength")
        strength = s == 0 ? 1.0 : s
    }
    func activeLoRA() -> (path: String, strength: Float, name: String)? {
        guard let id = selectedID,
              let lora = LoRARegistry.load().first(where: { $0.id == id })
        else { return nil }
        return (lora.filePath, Float(strength), lora.name)
    }
}

final class TrainerModel: ObservableObject, @unchecked Sendable {
    static let shared = TrainerModel()

    @Published var isTraining = false
    @Published var step = 0
    @Published var totalSteps = 0
    @Published var loss: Float = 0
    @Published var peakText = ""
    @Published var elapsedText = ""
    @Published var statusText = "Idle"
    @Published var lastError: String?
    @Published var loras: [TrainedLoRA] = LoRARegistry.load()
    @Published var resumable: TrainRunState?
    @Published var abBusy = false
    @Published var abDoneForRun: String?

    private let engine = LoRATrainingEngine()
    private var state: TrainRunState?
    private var runStartedAt: Date?
    private var elapsedTimer: Timer?
    private let queue = DispatchQueue(label: "personaspike.trainer")

    private init() { scanResumable() }

    static var trainerAvailable: Bool { LoRATrainingEngine.isAvailable }
    static var baseModelReady: Bool { AppFiles.isDownloaded(ModelCatalog.realisticVision) }

    // MARK: - sources

    struct PersonaSource: Identifiable {
        var id: String
        var label: String
        var images: [URL]
    }

    /// Personas with at least one generated image on disk — the
    /// "saved persona's image set" source.
    static func personaSources() -> [PersonaSource] {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: AppFiles.personasDir,
                                                     includingPropertiesForKeys: nil) else { return [] }
        var out: [PersonaSource] = []
        for dir in dirs where (try? dir.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
            let kinds = ["portrait", "fullbody", "scene1", "scene2"]
            let images = kinds.map { dir.appendingPathComponent("\($0).png") }
                .filter { fm.fileExists(atPath: $0.path) }
            guard !images.isEmpty else { continue }
            var label = dir.lastPathComponent
            if let data = try? Data(contentsOf: dir.appendingPathComponent("run.json")),
               let cp = try? JSONDecoder().decode(RunCheckpoint.self, from: data),
               let plan = cp.plan {
                label = "\(plan.name) (\(images.count) images)"
            }
            out.append(PersonaSource(id: dir.lastPathComponent, label: label, images: images))
        }
        return out
    }

    // MARK: - run control

    func start(name: String, sourceDescription: String, imageURLs: [URL]) {
        guard !isTraining else { return }
        let trigger = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trigger.isEmpty, !imageURLs.isEmpty else { return }
        let runID = Self.slug(trigger) + "-\(Int(Date().timeIntervalSince1970))"
        let runDir = AppFiles.trainRunDir(runID)
        let sourceDir = runDir.appendingPathComponent("source", isDirectory: true)
        try? FileManager.default.createDirectory(at: sourceDir, withIntermediateDirectories: true)
        var copied: [String] = []
        for (i, url) in imageURLs.enumerated() {
            let dest = sourceDir.appendingPathComponent("img-\(i).\(url.pathExtension.isEmpty ? "png" : url.pathExtension)")
            if (try? FileManager.default.copyItem(at: url, to: dest)) != nil {
                copied.append(dest.path)
            }
        }
        guard !copied.isEmpty else {
            lastError = "Could not copy the training images into the run folder."
            return
        }
        let config = TrainerConfig.derive(imageCount: copied.count)
        var st = TrainRunState(id: runID, name: trigger, sourceDescription: sourceDescription,
                               imagePaths: copied, config: config, status: "training")
        st.startedAt = Date()
        state = st
        persist()
        writeManifest()
        RunLog.shared.beginRun("train \(trigger)")
        RunLog.shared.log("TRAIN START id=\(runID) source=\(sourceDescription) images=\(copied.count) "
            + "rank=\(config.rank) lr=\(config.learningRate) steps=\(config.totalSteps) res=\(config.resolution)")
        launchEngine(resumeFrom: nil)
    }

    func resume() {
        guard !isTraining, let st = resumable else { return }
        state = st
        let runDir = AppFiles.trainRunDir(st.id)
        let ckpts = (try? FileManager.default.contentsOfDirectory(atPath: runDir.path))?
            .filter { $0.hasPrefix("ckpt-step") && $0.hasSuffix(".safetensors") }
            .sorted() ?? []
        guard let last = ckpts.last else {
            lastError = "No checkpoint found in the run folder."
            return
        }
        RunLog.shared.beginRun("train resume \(st.name)")
        RunLog.shared.log("TRAIN RESUME UI id=\(st.id) ckpt=\(last)")
        launchEngine(resumeFrom: runDir.appendingPathComponent(last).path)
    }

    func stop() {
        engine.cancel()
    }

    private func launchEngine(resumeFrom: String?) {
        guard let st = state else { return }
        let request = TrainRequest(
            modelPath: AppFiles.modelURL(ModelCatalog.realisticVision).path,
            imagePaths: st.imagePaths, trigger: st.name, config: st.config,
            runDir: AppFiles.trainRunDir(st.id).path,
            resumeCheckpoint: resumeFrom)
        DispatchQueue.main.async {
            self.isTraining = true
            self.totalSteps = st.config.totalSteps
            self.step = st.step
            self.statusText = resumeFrom == nil ? "Training…" : "Resuming…"
            self.lastError = nil
            self.runStartedAt = Date()
            self.startElapsedTimer()
        }
        engine.onLog = { line in RunLog.shared.log(line) }
        engine.onStep = { [weak self] step, total, loss, peak in
            guard let self else { return }
            DispatchQueue.main.async {
                self.step = step
                self.totalSteps = total
                self.loss = loss
                self.peakText = AppFiles.formatBytes(peak)
                self.statusText = "Step \(step)/\(total) · loss \(String(format: "%.4f", loss)) · peak \(AppFiles.formatBytes(peak))"
            }
            if var s = self.state {
                s.step = step
                s.lastLoss = loss
                s.peakBytes = peak
                s.updatedAt = Date()
                self.state = s
                if step % 10 == 0 { self.persist() }
            }
        }
        queue.async { [weak self] in
            guard let self else { return }
            let outcome = self.engine.train(request)
            DispatchQueue.main.async {
                self.isTraining = false
                self.elapsedTimer?.invalidate()
                switch outcome {
                case .completed(let finalLoss, let steps, let exportPath):
                    if var s = self.state {
                        s.status = "complete"
                        s.step = steps
                        s.lastLoss = finalLoss
                        s.updatedAt = Date()
                        self.state = s
                        self.persist()
                    }
                    LoRARegistry.register(TrainedLoRA(
                        id: st.id, name: st.name, filePath: exportPath,
                        runDir: AppFiles.trainRunDir(st.id).path,
                        finalLoss: finalLoss, imageCount: st.imagePaths.count,
                        rank: st.config.rank, createdAt: Date()))
                    self.loras = LoRARegistry.load()
                    self.statusText = "Done — final loss \(String(format: "%.4f", finalLoss))"
                    RunLog.shared.log("TRAIN DONE id=\(st.id) steps=\(steps) finalLoss=\(finalLoss) export=\(exportPath)")
                    self.resumable = nil
                case .failed(let message):
                    if var s = self.state {
                        s.status = "failed"
                        s.note = message
                        s.updatedAt = Date()
                        self.state = s
                        self.persist()
                    }
                    self.lastError = message
                    self.statusText = "Training failed"
                    RunLog.shared.log("TRAIN FAILED id=\(st.id): \(message)")
                case .cancelled(let step):
                    if var s = self.state {
                        s.status = "training"  // resumable by design
                        s.step = step
                        s.updatedAt = Date()
                        self.state = s
                        self.persist()
                    }
                    self.statusText = "Stopped at step \(step) — resumable"
                    RunLog.shared.log("TRAIN STOPPED id=\(st.id) step=\(step)")
                    self.scanResumable()
                }
                RunLog.shared.endRun("train \(st.name)")
            }
        }
    }

    // MARK: - A/B proof

    /// Same seed, same prompt, LoRA off vs on — both images plus a
    /// side-by-side composite land in the run folder. This is the
    /// spike's pass/fail evidence for "the LoRA visibly bends
    /// generation toward the training set".
    func runABProof(lora: TrainedLoRA) {
        guard !abBusy, !isTraining else { return }
        abBusy = true
        queue.async { [weak self] in
            guard let self else { return }
            defer { DispatchQueue.main.async { self.abBusy = false } }
            let policy = DeviceTier.standard.imagePolicy
            let runDir = URL(fileURLWithPath: lora.runDir)
            let prompt = "photorealistic portrait photo of \(lora.name), head and shoulders, studio light"
            RunLog.shared.log("AB PROOF start run=\(lora.id) prompt=\"\(prompt)\"")
            func generate(loraPath: String?, tag: String) -> URL? {
                let request = SDRequest(
                    modelPath: AppFiles.modelURL(ModelCatalog.realisticVision).path,
                    vaePath: AppFiles.modelURL(ModelCatalog.sdVAE).path,
                    prompt: prompt,
                    negativePrompt: "blurry, deformed, low quality, cartoon",
                    width: 512, height: 512, steps: 20, seed: 1234, cfgScale: 7.0,
                    backend: policy.backend, wtype: policy.wtype,
                    tensorTypeRules: policy.tensorTypeRules,
                    flashAttn: policy.flashAttn, vaeTileSize: policy.vaeTileSize,
                    loraPath: loraPath, loraStrength: 1.0)
                let result = SDEngine.shared.generate(request, onProgress: { _, _ in },
                                                      onPreview: { _, _, _, _ in },
                                                      onLogLine: { RunLog.shared.log($0) })
                switch result {
                case .success(let output):
                    guard let png = Orchestrator.pngData(rgb: output.rgb, width: output.width,
                                                         height: output.height) else { return nil }
                    let url = runDir.appendingPathComponent("ab-\(tag).png")
                    try? png.write(to: url)
                    RunLog.shared.log("AB PROOF \(tag) → \(url.lastPathComponent)")
                    return url
                case .failure(let error):
                    RunLog.shared.log("AB PROOF \(tag) FAILED: \(error.localizedDescription)")
                    return nil
                }
            }
            let off = generate(loraPath: nil, tag: "off")
            let on = generate(loraPath: lora.filePath, tag: "on")
            if let off, let on {
                Self.sideBySide(off: off, on: on,
                                to: runDir.appendingPathComponent("ab-compare.png"))
                DispatchQueue.main.async { self.abDoneForRun = lora.id }
                RunLog.shared.log("AB PROOF DONE run=\(lora.id) compare=ab-compare.png")
            }
        }
    }

    private static func sideBySide(off: URL, on: URL, to dest: URL) {
        #if canImport(UIKit)
        guard let a = UIImage(contentsOfFile: off.path),
              let b = UIImage(contentsOfFile: on.path) else { return }
        let h = a.size.height
        let size = CGSize(width: a.size.width + b.size.width, height: h)
        UIGraphicsBeginImageContextWithOptions(size, true, 1)
        a.draw(at: .zero)
        b.draw(at: CGPoint(x: a.size.width, y: 0))
        let combined = UIGraphicsGetImageFromCurrentImageContext()
        UIGraphicsEndImageContext()
        if let png = combined?.pngData() { try? png.write(to: dest) }
        #endif
    }

    // MARK: - bookkeeping

    private func persist() {
        guard let s = state else { return }
        let url = AppFiles.trainRunDir(s.id).appendingPathComponent("train-state.json")
        if let data = try? JSONEncoder().encode(s) {
            try? data.write(to: url, options: .atomic)
        }
    }

    private func writeManifest() {
        guard let s = state else { return }
        let entries = s.imagePaths.map { path -> [String: Any] in
            let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? Int64 ?? -1
            return ["file": (path as NSString).lastPathComponent, "bytes": size]
        }
        let manifest: [String: Any] = [
            "run": s.id, "trigger": s.name, "source": s.sourceDescription,
            "rank": s.config.rank, "learningRate": s.config.learningRate,
            "steps": s.config.totalSteps, "resolution": s.config.resolution,
            "caption": s.name, "images": entries,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: AppFiles.trainRunDir(s.id).appendingPathComponent("manifest.json"))
        }
    }

    private func scanResumable() {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: AppFiles.trainRunsDir, includingPropertiesForKeys: nil)
        else { resumable = nil; return }
        var found: TrainRunState?
        for dir in dirs {
            let url = dir.appendingPathComponent("train-state.json")
            if let data = try? Data(contentsOf: url),
               let st = try? JSONDecoder().decode(TrainRunState.self, from: data),
               st.status == "training" {
                let hasCkpt = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? [])
                    .contains { $0.hasPrefix("ckpt-step") }
                if hasCkpt { found = st }
            }
        }
        resumable = found
    }

    private func startElapsedTimer() {
        elapsedTimer?.invalidate()
        elapsedTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let self, let start = self.runStartedAt else { return }
            let s = Int(Date().timeIntervalSince(start))
            self.elapsedText = String(format: "%d:%02d", s / 60, s % 60)
        }
    }

    private static func slug(_ name: String) -> String {
        let allowed = CharacterSet.alphanumerics
        let cleaned = name.unicodeScalars.map { allowed.contains($0) ? Character($0) : "-" }
        let s = String(cleaned).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return s.isEmpty ? "lora" : s.lowercased()
    }
}
