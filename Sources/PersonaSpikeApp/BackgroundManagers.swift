import Foundation
#if canImport(UIKit)
import UIKit
import AVKit
import AVFoundation
import BackgroundTasks

// MARK: - Arm B: PiP live preview

/// Feeds the generation's per-step preview frames into an
/// AVSampleBufferDisplayLayer driving an AVPictureInPictureController
/// (sample-buffer content source). The PiP window shows the actual
/// evolving image + stage/step text composed into every frame — a
/// genuine preview feature. Auto-starts from inline when the app
/// backgrounds (canStartPictureInPictureAutomaticallyFromInline).
final class PiPPreviewController: NSObject, @unchecked Sendable {
    static let shared = PiPPreviewController()

    let displayLayer = AVSampleBufferDisplayLayer()
    private var pipController: AVPictureInPictureController?
    private var currentPixelBuffer: CVPixelBuffer?
    private var currentCaption: String = "PersonaSpike"
    private var stageText: String = ""
    /// Build 6: true once a real SD preview frame has been pushed —
    /// before that, the placeholder frame (below) is what PiP shows.
    private var hasRealFrame = false
    private var frameCounter: Int64 = 0
    private var tickTimer: Timer?
    private var playing = true
    private let lock = NSLock()
    /// Build-3 fix: enqueueCurrentFrame was called from the tick
    /// timer (main) AND pushFrame (SD thread) concurrently — the
    /// display layer isn't thread-safe and frame timestamps could go
    /// backwards. All enqueuing now serialises on this queue.
    private let pipQueue = DispatchQueue(label: "personaspike.pip")

    var isActive: Bool { pipController?.isPictureInPictureActive ?? false }

    func start() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            // Audio session first: PiP requires an active .playback
            // session before the controller is created.
            do {
                try AVAudioSession.sharedInstance().setCategory(.playback, mode: .moviePlayback)
                try AVAudioSession.sharedInstance().setActive(true)
            } catch {
                RunLog.shared.log("PIP: audio session failed: \(error.localizedDescription)")
            }
            guard AVPictureInPictureController.isPictureInPictureSupported() else {
                RunLog.shared.log("PIP: not supported on this device")
                return
            }
            if self.pipController == nil {
                let source = AVPictureInPictureController.ContentSource(
                    sampleBufferDisplayLayer: self.displayLayer,
                    playbackDelegate: self)
                let controller = AVPictureInPictureController(contentSource: source)
                controller.delegate = self
                controller.canStartPictureInPictureAutomaticallyFromInline = true
                self.pipController = controller
                RunLog.shared.log("PIP: controller ready (auto-start from inline)")
            }
            self.tickTimer?.invalidate()
            self.tickTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
                self?.enqueueCurrentFrame()
            }
            // Build 6: enqueue a placeholder stage frame NOW, so
            // PiP has a frame (and can auto-start on backgrounding)
            // during the text stage — builds ≤5 enqueued nothing
            // until the first SD preview, deep in the image stage.
            self.pushPlaceholderFrame()
        }
    }

    func stop() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.tickTimer?.invalidate()
            self.tickTimer = nil
            if self.pipController?.isPictureInPictureActive == true {
                self.pipController?.stopPictureInPicture()
            }
        }
    }

    func setStageText(_ text: String) {
        let changed: Bool = lock.withLock {
            let c = stageText != text
            stageText = text
            return c
        }
        // Build 6: keep the placeholder frame's text current while
        // no real frame exists yet (the whole text stage). Once real
        // previews flow, pushFrame bakes the stage into each frame.
        if changed, !lock.withLock({ hasRealFrame }) {
            pushPlaceholderFrame()
        }
    }

    /// Compose preview + caption into a pixel buffer and enqueue it.
    func pushFrame(rgb: Data, width: Int, height: Int, caption: String) {
        lock.withLock { currentCaption = caption }
        guard let image = Self.composeImage(rgb: rgb, width: width, height: height,
                                            caption: caption, stage: lock.withLock { stageText }) else { return }
        if let buffer = Self.pixelBuffer(from: image) {
            lock.withLock { currentPixelBuffer = buffer; hasRealFrame = true }
        }
        enqueueCurrentFrame()
    }

    /// Build 6: a stage-text placeholder frame (dark card, app name
    /// + current stage). Composed in start() and on every stage
    /// change until the first real preview arrives, so arm B can
    /// start PiP from the moment the run begins.
    private func pushPlaceholderFrame() {
        let stage = lock.withLock { stageText }
        let caption = lock.withLock { currentCaption }
        guard let image = Self.composePlaceholder(stage: stage, caption: caption),
              let buffer = Self.pixelBuffer(from: image) else { return }
        lock.withLock { currentPixelBuffer = buffer }
        enqueueCurrentFrame()
    }

    private static func composePlaceholder(stage: String, caption: String) -> CGImage? {
        let size = CGSize(width: 512, height: 768)
        let renderer = UIGraphicsImageRenderer(size: size)
        let image = renderer.image { context in
            UIColor(red: 0.10, green: 0.10, blue: 0.14, alpha: 1).setFill()
            context.fill(CGRect(origin: .zero, size: size))
            let title: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 34),
                .foregroundColor: UIColor.white,
            ]
            let body: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 26),
                .foregroundColor: UIColor.lightGray,
            ]
            ("PersonaSpike" as NSString).draw(in: CGRect(x: 32, y: 300, width: 448, height: 44),
                                              withAttributes: title)
            let text = stage.isEmpty ? caption : stage
            (text as NSString).draw(in: CGRect(x: 32, y: 356, width: 448, height: 130),
                                    withAttributes: body)
        }
        return image.cgImage
    }

    private func enqueueCurrentFrame() {
        pipQueue.async { [weak self] in self?.enqueueCurrentFrameOnQueue() }
    }

    private func enqueueCurrentFrameOnQueue() {
        guard let pixelBuffer = lock.withLock({ currentPixelBuffer }) else { return }
        if displayLayer.status == .failed {
            displayLayer.flush()
        }
        var formatDescription: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: kCFAllocatorDefault,
                                                     imageBuffer: pixelBuffer,
                                                     formatDescriptionOut: &formatDescription)
        guard let formatDescription else { return }
        frameCounter += 1
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 1),
                                        presentationTimeStamp: CMTime(value: frameCounter, timescale: 1),
                                        decodeTimeStamp: .invalid)
        var sampleBuffer: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: kCFAllocatorDefault,
                                                 imageBuffer: pixelBuffer,
                                                 formatDescription: formatDescription,
                                                 sampleTiming: &timing,
                                                 sampleBufferOut: &sampleBuffer)
        if let sampleBuffer {
            // Display immediately, don't wait for the timestamp.
            if let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: true),
               CFArrayGetCount(attachments) > 0 {
                let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
                CFDictionarySetValue(dict,
                                     Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
                                     Unmanaged.passUnretained(kCFBooleanTrue).toOpaque())
            }
            displayLayer.enqueue(sampleBuffer)
        }
    }

    private static func composeImage(rgb: Data, width: Int, height: Int, caption: String, stage: String) -> CGImage? {
        guard rgb.count == width * height * 3 else { return nil }
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        rgb.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            let s = src.bindMemory(to: UInt8.self)
            for i in 0..<(width * height) {
                rgba[i * 4] = s[i * 3]; rgba[i * 4 + 1] = s[i * 3 + 1]; rgba[i * 4 + 2] = s[i * 3 + 2]
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let base = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                 bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                 bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                 provider: provider, decode: nil, shouldInterpolate: false,
                                 intent: .defaultIntent) else { return nil }
        let size = CGSize(width: width, height: height)
        let renderer = UIGraphicsImageRenderer(size: size)
        let composed = renderer.image { context in
            UIImage(cgImage: base).draw(in: CGRect(origin: .zero, size: size))
            let barHeight = max(48, height / 12)
            UIColor.black.withAlphaComponent(0.65).setFill()
            context.fill(CGRect(x: 0, y: height - barHeight, width: width, height: barHeight))
            let text = stage.isEmpty ? caption : "\(stage) — \(caption)"
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: CGFloat(max(20, height / 28))),
                .foregroundColor: UIColor.white,
            ]
            (text as NSString).draw(in: CGRect(x: 16, y: CGFloat(height - barHeight + 8),
                                               width: CGFloat(width - 32), height: CGFloat(barHeight - 12)),
                                    withAttributes: attributes)
        }
        return composed.cgImage
    }

    private static func pixelBuffer(from image: CGImage) -> CVPixelBuffer? {
        let width = image.width, height = image.height
        var buffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                  kCVPixelFormatType_32BGRA, attrs as CFDictionary,
                                  &buffer) == kCVReturnSuccess, let buffer else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer),
                                      width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue |
                                        CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buffer
    }
}

extension PiPPreviewController: AVPictureInPictureSampleBufferPlaybackDelegate {
    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    setPlaying playing: Bool) {
        self.playing = playing
        RunLog.shared.log("PIP: setPlaying \(playing)")
    }
    func pictureInPictureControllerTimeRangeForPlayback(_ controller: AVPictureInPictureController) -> CMTimeRange {
        CMTimeRange(start: .zero, duration: .positiveInfinity)
    }
    func pictureInPictureControllerIsPlaybackPaused(_ controller: AVPictureInPictureController) -> Bool {
        !playing
    }
    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    didTransitionToRenderSize newRenderSize: CMVideoDimensions) {}
    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    skipByInterval skipInterval: CMTime,
                                    completion: @escaping () -> Void) {
        completion()
    }
}

extension PiPPreviewController: AVPictureInPictureControllerDelegate {
    func pictureInPictureControllerWillStartPictureInPicture(_ controller: AVPictureInPictureController) {
        RunLog.shared.log("PIP: willStart")
    }
    func pictureInPictureControllerDidStartPictureInPicture(_ controller: AVPictureInPictureController) {
        RunLog.shared.log("PIP: didStart — app may now background")
    }
    func pictureInPictureControllerDidStopPictureInPicture(_ controller: AVPictureInPictureController) {
        RunLog.shared.log("PIP: didStop (closed or returned to app)")
    }
    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    failedToStartPictureInPictureWithError error: Error) {
        RunLog.shared.log("PIP: FAILED to start: \(error.localizedDescription)")
    }
}

// MARK: - Arm C: BGContinuedProcessingTask

/// Box around the system task so the orchestrator never touches
/// BackgroundTasks types directly.
final class BGContinuedTaskBox: @unchecked Sendable {
    let task: BGContinuedProcessingTask
    private let completeLock = NSLock()
    private var didComplete = false
    init(_ task: BGContinuedProcessingTask) {
        self.task = task
        task.progress.totalUnitCount = 1000
        task.progress.completedUnitCount = 0
    }
    func report(fraction: Double, subtitle: String) {
        // Never report 100% before the run is truly done.
        let units = Int64(min(0.999, max(0, fraction)) * 1000)
        task.progress.completedUnitCount = units
        task.updateTitle("Creating persona", subtitle: subtitle)
    }
    /// Idempotent (build-3 fix): the expiration handler and the
    /// orchestrator's own fail/stop paths can both reach completion —
    /// setTaskCompleted must be called exactly once per task.
    func complete(success: Bool) {
        let first: Bool = completeLock.withLock {
            if didComplete { return false }
            didComplete = true
            return true
        }
        guard first else { return }
        if success { task.progress.completedUnitCount = 1000 }
        task.setTaskCompleted(success: success)
    }
}

enum BGContinuedManager {
    /// The one identifier arm C ever submits — fixed, not unique
    /// per run. The app runs one generation at a time (the Create
    /// button is disabled while a run is active), so a single
    /// identifier suffices; resubmitting while a task with this
    /// identifier is still queued replaces that request. A fixed
    /// identifier is also what makes launch-time registration
    /// possible: the identifier must be known before any UI exists.
    static let taskID = "com.andrepato.personaspike.gen"
    /// The wildcard form is a *permission pattern* and belongs ONLY
    /// in Info.plist (BGTaskSchedulerPermittedIdentifiers).
    /// BGTaskScheduler registrations are keyed by the exact
    /// identifier string: builds ≤4 registered the launch handler
    /// under this literal wildcard string while submitting concrete
    /// "…gen.<suffix>" identifiers, so no registration ever matched
    /// a submission and the first arm-C submit aborted the app in
    /// BGTaskScheduler's _handleSubmissionWithoutRegistration
    /// assertion (build-4 crash, 2026-11-27). Kept here only so the
    /// plist entry and this explanation stay next to each other.
    static let wildcardID = "com.andrepato.personaspike.gen.*"

    private nonisolated(unsafe) static var registeredStorage = false
    private static let registerLock = NSLock()
    /// True only when BGTaskScheduler.register has actually returned
    /// true in this process — set from the return value, never
    /// assumed in advance.
    static var isRegistered: Bool { registerLock.withLock { registeredStorage } }
    private static func setRegistered(_ value: Bool) {
        registerLock.withLock { registeredStorage = value }
    }

    /// Register the launch handler for taskID, wired to the
    /// orchestrator. Called unconditionally from the app delegate's
    /// didFinishLaunchingWithOptions — during launch, before any UI
    /// can submit — and on every launch, because the scheduler's
    /// registration table is per-process and the system may launch
    /// the app in the background to deliver the task. Idempotent
    /// within a process: after a successful registration, later
    /// calls are no-ops (registering the same identifier twice is
    /// itself an error). Build 6: called ONLY from the app delegate
    /// at launch — submit() never registers (see submit()).
    @discardableResult
    static func registerHandler() -> Bool {
        if isRegistered { return true }
        let ok = BGTaskScheduler.shared.register(forTaskWithIdentifier: taskID, using: nil) { task in
            guard let continued = task as? BGContinuedProcessingTask else {
                task.setTaskCompleted(success: false)
                return
            }
            RunLog.shared.log("BG TASK: launched by system (\(continued.identifier))")
            let box = BGContinuedTaskBox(continued)
            Orchestrator.shared.bgContinuedTask = box
            continued.expirationHandler = {
                RunLog.shared.log("BG TASK: EXPIRATION handler fired")
                Orchestrator.shared.stop()
                box.complete(success: false)
            }
            // If a checkpoint exists, (re)drive it to completion.
            // Build-3 fix: decide on the main queue — the handler
            // runs on a background queue while isRunning/resumable
            // are published through main, so checking here raced and
            // could start a second run over the same checkpoint.
            // Build 6: attach-only — resume only when no run is
            // active AND the app is not in the foreground (a task
            // delivered while André is looking at the app must not
            // hijack the UI with a second drive of the checkpoint;
            // isRunning is now set synchronously by start/resume,
            // so this check is reliable).
            DispatchQueue.main.async {
                if Orchestrator.shared.resumable != nil && !Orchestrator.shared.isRunning
                    && UIApplication.shared.applicationState != .active {
                    Orchestrator.shared.resume()
                }
            }
        }
        setRegistered(ok)
        RunLog.shared.log("BG registered: \(taskID) → \(ok)")
        return ok
    }

    /// Submit from the Generate tap (explicit user action — required
    /// by the API). Requests .gpu when the scheduler says the device
    /// supports it; if that submission throws, retries without it
    /// (the compact tier's image stage is CPU-only by policy anyway;
    /// the entitlement may not be in the profile).
    ///
    /// Defensive (build 5): submitting an identifier that has no
    /// registration raises an Objective-C assertion that Swift
    /// cannot catch — it aborts the process (the build-4 crash).
    /// So submitTaskRequest is only ever called after registration
    /// has been confirmed in this process.
    ///
    /// Build 6: registration happens ONLY at launch (app delegate).
    /// Build 5's submit() defensively re-registered when the flag
    /// was missing — but calling register() after launch is itself
    /// the documented assertion risk the launch registration exists
    /// to avoid, so the late path is gone: no confirmed registration
    /// means BG SUBMIT FAILED, return false, and the run continues
    /// in the foreground only. registerHandler() remains idempotent
    /// and launch-only; its doc comment said "submit() may call it
    /// again" — it no longer does.
    @discardableResult
    static func submit() -> Bool {
        if !isRegistered {
            RunLog.shared.log("BG SUBMIT FAILED \(taskID): no launch registration in this process; run continues in foreground only")
            return false
        }
        func makeRequest(withGPU: Bool) -> BGContinuedProcessingTaskRequest {
            let request = BGContinuedProcessingTaskRequest(identifier: taskID,
                                                           title: "Creating persona",
                                                           subtitle: "Starting…")
            request.strategy = .queue
            if withGPU { request.requiredResources = .gpu }
            return request
        }
        let gpuSupported = BGTaskScheduler.supportedResources.contains(.gpu)
        RunLog.shared.log("BG SUBMIT \(taskID) (gpu requested: \(gpuSupported))")
        do {
            try BGTaskScheduler.shared.submit(makeRequest(withGPU: gpuSupported))
            RunLog.shared.log("BG SUBMIT OK \(taskID)")
            return true
        } catch {
            RunLog.shared.log("BG SUBMIT FAILED \(taskID) (gpu=\(gpuSupported)): \(error.localizedDescription)")
            if gpuSupported {
                do {
                    try BGTaskScheduler.shared.submit(makeRequest(withGPU: false))
                    RunLog.shared.log("BG SUBMIT OK \(taskID) (without GPU resource)")
                    return true
                } catch {
                    RunLog.shared.log("BG SUBMIT FAILED \(taskID) (no GPU): \(error.localizedDescription)")
                }
            }
            return false
        }
    }
}
#endif
