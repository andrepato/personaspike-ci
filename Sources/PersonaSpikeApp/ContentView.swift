import SwiftUI
import PhotosUI
#if canImport(UIKit)
import UIKit
import AVFoundation

/// Hosts the AVSampleBufferDisplayLayer inline — this is the surface
/// PiP auto-starts from when the app backgrounds.
struct PiPHostView: UIViewRepresentable {
    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.backgroundColor = .black
        let layer = PiPPreviewController.shared.displayLayer
        layer.videoGravity = .resizeAspect
        view.layer.addSublayer(layer)
        return view
    }
    func updateUIView(_ uiView: UIView, context: Context) {
        PiPPreviewController.shared.displayLayer.frame = uiView.bounds
    }
}
#endif

struct ContentView: View {
    @StateObject private var orchestrator = Orchestrator.shared
    @StateObject private var preview = OrchestratorPreview.shared
    @State private var instruction: String = "a 28-year-old Italian pottery instructor, warm, funny"
    @State private var followUp: String = ""
    @State private var arm: Arm = .pip
    @State private var downloadStates: [String: Downloader.State] = [:]
    @State private var raceText: String = ""
    @State private var sourceOverride: DownloadSource?
    @State private var showLog = false
    @State private var logText: String = ""
    @State private var bgSubmitError: String?
    @State private var tier = DeviceTier.current()
    // Build 9 (LoRA training)
    @StateObject private var trainer = TrainerModel.shared
    @StateObject private var loraSelection = LoRASelection.shared
    @State private var trainName: String = ""
    @State private var trainSourcePersonaID: String?
    @State private var photoItems: [PhotosPickerItem] = []
    @State private var photoURLs: [URL] = []
    // Build 11: the prepared diagnostics archive (zip) for sharing.
    @State private var diagnosticsArchiveURL: URL?

    private var modelsReady: Bool {
        tier.requiredFiles.allSatisfy { AppFiles.isDownloaded($0) }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    headerSection
                    modelsSection
                    createSection
                    if orchestrator.isRunning || orchestrator.plan != nil { progressSection }
                    if let plan = orchestrator.plan { planSection(plan) }
                    if !orchestrator.gallery.isEmpty { gallerySection }
                    if orchestrator.plan != nil { iterateSection }
                    trainSection
                    if !trainer.loras.isEmpty { loraSection }
                    logSection
                }
                .padding()
            }
            .navigationTitle("PersonaSpike")
            .sheet(isPresented: $showLog) { logSheet }
        }
        .onAppear {
            Downloader.shared.onStateChange = { state in
                DispatchQueue.main.async { downloadStates[state.fileName] = state }
            }
            Downloader.shared.onRaceResult = { result in
                DispatchQueue.main.async {
                    raceText = "Fastest source: \(result.source.label)" +
                        (result.bytesPerSecond > 0 ? String(format: " at %.2f MB/s", result.bytesPerSecond / 1_000_000) : "")
                }
            }
            for state in Downloader.shared.allStates() { downloadStates[state.fileName] = state }
            sourceOverride = Downloader.shared.sourceOverride
        }
    }

    // MARK: Sections

    private var headerSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(tier.label).font(.subheadline).foregroundStyle(.secondary)
            if tier == .unsupported {
                // Build 6: say it before any run is attempted — this
                // device's headroom fits no text model in the
                // catalogue, and a Create tap will be refused openly
                // with the numbers (LLM PREFLIGHT REFUSED in the log)
                // rather than dying inside the model load.
                Label("This device doesn't have enough memory headroom for the on-device text models — persona runs will be refused with the exact numbers in the run log.",
                      systemImage: "exclamationmark.triangle")
                    .font(.footnote).foregroundStyle(.orange)
            }
            if ProcessInfo.processInfo.isLowPowerModeEnabled {
                Label("Low Power Mode is ON — generation and downloads will be slow. Turn it off for a fair test.",
                      systemImage: "battery.25")
                    .font(.footnote).foregroundStyle(.orange)
            }
            Text("Free space: \(AppFiles.formatBytes(AppFiles.freeBytes()))")
                .font(.footnote).foregroundStyle(.secondary)
        }
    }

    private var modelsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Models").font(.headline)
            if !raceText.isEmpty {
                Text(raceText).font(.footnote).foregroundStyle(.blue)
            }
            Picker("Download source", selection: $sourceOverride) {
                Text("Auto (race)").tag(DownloadSource?.none)
                ForEach(DownloadSource.allCases, id: \.self) { source in
                    Text(source.label).tag(DownloadSource?.some(source))
                }
            }
            .pickerStyle(.menu)
            .onChange(of: sourceOverride) { _, newValue in
                Downloader.shared.sourceOverride = newValue
            }
            ForEach(tier.offeredFiles) { file in
                modelRow(file)
            }
            Button("Race sources + download all for this tier") {
                Task {
                    _ = await Downloader.shared.raceSources(sampleFile: ModelCatalog.sdVAE)
                    for file in tier.requiredFiles where !AppFiles.isDownloaded(file) {
                        Downloader.shared.enqueue(file)
                    }
                }
            }
            .buttonStyle(.bordered)
            .disabled(orchestrator.isRunning)
        }
    }

    private func modelRow(_ file: ModelCatalog.ModelFile) -> some View {
        let downloaded = AppFiles.isDownloaded(file)
        let state = downloadStates[file.fileName]
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(file.label).font(.subheadline)
                Spacer()
                if downloaded {
                    Label("Verified", systemImage: "checkmark.seal").font(.caption).foregroundStyle(.green)
                } else {
                    Button("Download") { Downloader.shared.enqueue(file) }
                        .font(.caption)
                        .disabled(state?.status == .downloading || state?.status == .verifying)
                }
            }
            if let state, !downloaded {
                switch state.status {
                case .downloading, .queued:
                    ProgressView(value: state.fraction)
                    Text("\(AppFiles.formatBytes(state.bytesWritten)) of \(AppFiles.formatBytes(state.totalBytes)) · \(Int(state.fraction * 100))% · \(Int(state.elapsed))s · \(state.sourceLabel)")
                        .font(.caption2).foregroundStyle(.secondary)
                case .verifying:
                    ProgressView(value: state.verifyFraction)
                    Text("Verifying SHA-256… \(Int(state.verifyFraction * 100))% · \(AppFiles.formatBytes(state.verifiedBytes)) of \(AppFiles.formatBytes(state.totalBytes)) · \(Int(state.verifyElapsed))s")
                        .font(.caption2).foregroundStyle(.secondary)
                case .paused:
                    Text("Paused at \(AppFiles.formatBytes(state.bytesWritten)) — tap Download to resume")
                        .font(.caption2).foregroundStyle(.orange)
                case .failed(let message):
                    Text(message).font(.caption2).foregroundStyle(.red)
                case .complete:
                    EmptyView()
                }
            }
        }
    }

    private var createSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Create a persona").font(.headline)
            TextField("Describe the person…", text: $instruction, axis: .vertical)
                .textFieldStyle(.roundedBorder)
                .lineLimit(2...4)
            Picker("Background arm", selection: $arm) {
                ForEach(Arm.allCases, id: \.self) { a in Text(a.label).tag(a) }
            }
            .pickerStyle(.segmented)
            if !modelsReady {
                Text("Download the text model + this tier's image model first (Models above).")
                    .font(.footnote).foregroundStyle(.orange)
            }
            HStack {
                Button("Create persona") {
                    if arm == .bgContinued {
                        // Arm C submission must happen synchronously
                        // inside the tap (explicit user action). On
                        // failure the run still starts, but in the
                        // foreground only — say so openly (build 5:
                        // a failed submission used to abort the app).
                        bgSubmitError = BGContinuedManager.submit()
                            ? nil
                            : "Background continuation couldn't be started — this run will stop if the app is backgrounded. Details in the run log."
                    }
                    orchestrator.start(instruction: instruction, arm: arm)
                }
                .buttonStyle(.borderedProminent)
                .disabled(orchestrator.isRunning || !modelsReady)
                if orchestrator.isRunning {
                    Button("Stop", role: .destructive) { orchestrator.stop() }
                        .buttonStyle(.bordered)
                }
            }
            if let resumable = orchestrator.resumable, !orchestrator.isRunning {
                Button("Resume unfinished run (\(resumable.completedKinds.count) images done)") {
                    if Arm(rawValue: resumable.arm) == .bgContinued {
                        bgSubmitError = BGContinuedManager.submit()
                            ? nil
                            : "Background continuation couldn't be started — this run will stop if the app is backgrounded. Details in the run log."
                    }
                    orchestrator.resume()
                }
                .buttonStyle(.bordered)
            }
            if let error = orchestrator.lastError {
                Text(error).font(.footnote).foregroundStyle(.red)
                diagnosticsShareControl
            }
            if let bgSubmitError {
                Text(bgSubmitError).font(.footnote).foregroundStyle(.orange)
            }
        }
    }

    private var progressSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(orchestrator.stageText).font(.headline)
            ProgressView(value: orchestrator.progressFraction)
            HStack {
                Text(orchestrator.progressDetail).font(.footnote).foregroundStyle(.secondary)
                Spacer()
                Text(orchestrator.elapsedText).font(.footnote).monospacedDigit()
            }
            #if canImport(UIKit)
            PiPHostView()
                .frame(height: 220)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            #endif
            if let data = preview.imageData, preview.width > 0,
               let image = Self.image(fromRGB: data, width: preview.width, height: preview.height) {
                Image(uiImage: image)
                    .resizable().scaledToFit()
                    .frame(maxHeight: 260)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            }
        }
    }

    private func planSection(_ plan: PersonaPlan) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Persona card").font(.headline)
            Text("\(plan.name), \(plan.age)").font(.title3).bold()
            planRow("Face", plan.appearance.face)
            planRow("Hair", plan.appearance.hair)
            planRow("Body", plan.appearance.body)
            planRow("Signature look", plan.appearance.signatureLook)
            planRow("Personality", plan.personality)
            planRow("Backstory", plan.backstory)
            planRow("Style", plan.styleNotes)
            if !orchestrator.diffLines.isEmpty {
                Text("Last revision").font(.subheadline).bold()
                ForEach(orchestrator.diffLines, id: \.self) { line in
                    Text("• \(line)").font(.caption)
                }
            }
        }
    }

    private func planRow(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.subheadline)
        }
    }

    private var gallerySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Gallery").font(.headline)
            ForEach(orchestrator.gallery.sorted(by: { $0.key < $1.key }), id: \.key) { kind, url in
                VStack(alignment: .leading, spacing: 2) {
                    Text(kind).font(.subheadline).bold()
                    if let image = UIImage(contentsOfFile: url.path) {
                        Image(uiImage: image).resizable().scaledToFit()
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                    }
                }
            }
        }
    }

    private var iterateSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Iterate").font(.headline)
            TextField("e.g. make her hair copper", text: $followUp)
                .textFieldStyle(.roundedBorder)
            Button("Revise + regenerate affected images") {
                orchestrator.revise(change: followUp)
            }
            .buttonStyle(.bordered)
            .disabled(orchestrator.isRunning || followUp.isEmpty)
        }
    }

    // MARK: Build 9 — LoRA training

    private var trainSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Train a LoRA").font(.headline)
            if !TrainerModel.trainerAvailable {
                Text("Trainer is not compiled into this build.")
                    .font(.caption).foregroundStyle(.secondary)
            } else if !TrainerModel.baseModelReady {
                Text("Download the Realistic Vision model first (Models section) — training runs on it.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Source images").font(.subheadline)
                ForEach(TrainerModel.personaSources(), id: \.id) { source in
                    Button {
                        trainSourcePersonaID = source.id
                        photoURLs = []
                    } label: {
                        HStack {
                            Image(systemName: trainSourcePersonaID == source.id && photoURLs.isEmpty
                                  ? "checkmark.circle.fill" : "circle")
                            Text(source.label).font(.caption)
                        }
                    }
                    .buttonStyle(.plain)
                }
                PhotosPicker(selection: $photoItems, maxSelectionCount: 24,
                             matching: .images) {
                    HStack {
                        Image(systemName: !photoURLs.isEmpty ? "checkmark.circle.fill" : "photo.on.rectangle")
                        Text(photoURLs.isEmpty ? "Pick photos…" : "\(photoURLs.count) photos picked")
                            .font(.caption)
                    }
                }
                .onChange(of: photoItems) { _, items in
                    loadPickedPhotos(items)
                }
                TextField("Name (becomes the trigger word)", text: $trainName)
                    .textFieldStyle(.roundedBorder)
                    .autocorrectionDisabled()
                if trainer.isTraining {
                    ProgressView(value: Double(trainer.step), total: Double(max(trainer.totalSteps, 1)))
                    Text("Step \(trainer.step)/\(trainer.totalSteps) · \(trainer.elapsedText) · loss \(String(format: "%.4f", trainer.loss)) · peak \(trainer.peakText)")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("Stop (keeps a resumable checkpoint)", role: .destructive) {
                        trainer.stop()
                    }
                    .buttonStyle(.bordered)
                } else {
                    Button("Train") { startTraining() }
                        .buttonStyle(.borderedProminent)
                        .disabled(trainName.trimmingCharacters(in: .whitespaces).isEmpty
                                  || (trainSourcePersonaID == nil && photoURLs.isEmpty)
                                  || orchestrator.isRunning)
                    if let resumable = trainer.resumable {
                        Button("Resume \u{201C}\(resumable.name)\u{201D} from step \(resumable.step)") {
                            trainer.resume()
                        }
                        .buttonStyle(.bordered)
                    }
                }
                if let error = trainer.lastError {
                    Text(error).font(.caption).foregroundStyle(.red)
                }
                Text(trainer.statusText).font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func loadPickedPhotos(_ items: [PhotosPickerItem]) {
        photoURLs = []
        trainSourcePersonaID = nil
        let staging = AppFiles.supportDir.appendingPathComponent("PhotoPicks", isDirectory: true)
        try? FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        Task {
            var urls: [URL] = []
            for (i, item) in items.enumerated() {
                if let data = try? await item.loadTransferable(type: Data.self) {
                    let url = staging.appendingPathComponent("pick-\(i).jpg")
                    try? data.write(to: url)
                    urls.append(url)
                }
            }
            await MainActor.run { photoURLs = urls }
        }
    }

    private func startTraining() {
        if !photoURLs.isEmpty {
            trainer.start(name: trainName, sourceDescription: "photos (\(photoURLs.count))",
                          imageURLs: photoURLs)
        } else if let pid = trainSourcePersonaID,
                  let source = TrainerModel.personaSources().first(where: { $0.id == pid }) {
            trainer.start(name: trainName, sourceDescription: "persona \(source.label)",
                          imageURLs: source.images)
        }
    }

    private var loraSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Trained LoRAs").font(.headline)
            ForEach(trainer.loras) { lora in
                HStack(alignment: .top) {
                    Button {
                        loraSelection.selectedID =
                            loraSelection.selectedID == lora.id ? nil : lora.id
                    } label: {
                        Image(systemName: loraSelection.selectedID == lora.id
                              ? "checkmark.circle.fill" : "circle")
                    }
                    .buttonStyle(.plain)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(lora.name).font(.subheadline).bold()
                        Text("rank \(lora.rank) · \(lora.imageCount) images · final loss \(String(format: "%.3f", lora.finalLoss))")
                            .font(.caption).foregroundStyle(.secondary)
                        if trainer.abDoneForRun == lora.id {
                            Text("A/B proof saved in the run folder (ab-off / ab-on / ab-compare).")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button(trainer.abBusy ? "…" : "A/B") { trainer.runABProof(lora: lora) }
                        .buttonStyle(.bordered)
                        .disabled(trainer.abBusy || trainer.isTraining || orchestrator.isRunning)
                }
            }
            if loraSelection.selectedID != nil {
                HStack {
                    Text("Strength").font(.caption)
                    Slider(value: $loraSelection.strength, in: 0 ... 1.5, step: 0.05)
                    Text(String(format: "%.2f", loraSelection.strength))
                        .font(.caption).monospacedDigit()
                }
                Text("Applies to Realistic Vision generations (not the SDXL tier).")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private var logSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button("View run log") { showLog = true }.buttonStyle(.bordered)
                ShareLink(item: AppFiles.runLogURL) { Text("Share run log") }
                    .buttonStyle(.bordered)
            }
            diagnosticsShareControl
        }
    }

    /// Build 11 (Codex review §3K / Claude §3.1): one tap prepares a
    /// zip with the run log (+ its rotated .old), this run's
    /// diagnostic file, the persona's run.json + diagnostics.txt and
    /// the bundled ggml collision report — then offers it to share.
    private var diagnosticsShareControl: some View {
        Group {
            if let url = diagnosticsArchiveURL {
                ShareLink(item: url) { Text("Share diagnostics") }
                    .buttonStyle(.bordered)
            } else {
                Button("Prepare diagnostics archive") {
                    diagnosticsArchiveURL = DiagnosticsArchive.build(
                        personaID: orchestrator.resumable?.personaID)
                }
                .buttonStyle(.bordered)
            }
        }
    }

    private var logSheet: some View {
        NavigationStack {
            ScrollView {
                Text(logText)
                    .font(.system(.caption2, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding()
            }
            .onAppear { logText = RunLog.shared.readAll() }
            .navigationTitle("Run log")
            .toolbar { Button("Done") { showLog = false } }
        }
    }

    private static func image(fromRGB data: Data, width: Int, height: Int) -> UIImage? {
        guard let png = Orchestrator.pngData(rgb: data, width: width, height: height) else { return nil }
        return UIImage(data: png)
    }
}

/// Build 11: stages the diagnostics bundle and zips it with the
/// system's upload coordination (no zip library needed). The zip is
/// copied out of the coordination block — the coordinated original
/// is deleted when the block returns.
enum DiagnosticsArchive {
    static func build(personaID: String?) -> URL? {
        let fm = FileManager.default
        let staging = fm.temporaryDirectory
            .appendingPathComponent("personaspike-diagnostics-\(UUID().uuidString)", isDirectory: true)
        do {
            try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        } catch {
            return nil
        }
        func copyIfExists(_ url: URL, as name: String? = nil) {
            guard fm.fileExists(atPath: url.path) else { return }
            try? fm.copyItem(at: url, to: staging.appendingPathComponent(name ?? url.lastPathComponent))
        }
        RunLog.shared.syncDiagnostic()
        copyIfExists(AppFiles.runLogURL)
        copyIfExists(AppFiles.runLogURL.appendingPathExtension("old"), as: "run-log.txt.old")
        if let diag = RunLog.shared.currentDiagnosticURL {
            copyIfExists(diag)
        }
        if let personaID {
            let dir = AppFiles.personaDir(personaID)
            copyIfExists(dir.appendingPathComponent("run.json"))
            copyIfExists(dir.appendingPathComponent("diagnostics.txt"))
        }
        if let report = AppFiles.collisionReportURL {
            copyIfExists(report)
        }
        let destination = fm.temporaryDirectory.appendingPathComponent("PersonaSpike-Diagnostics.zip")
        try? fm.removeItem(at: destination)
        var coordError: NSError?
        NSFileCoordinator().coordinate(readingItemAt: staging, options: .forUploading, error: &coordError) { zipURL in
            try? fm.copyItem(at: zipURL, to: destination)
        }
        try? fm.removeItem(at: staging)
        return fm.fileExists(atPath: destination.path) ? destination : nil
    }
}
