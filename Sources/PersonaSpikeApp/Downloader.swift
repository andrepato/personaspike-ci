import Foundation
import CryptoKit
#if canImport(UIKit)
import UIKit
#endif
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Download sources for the same HF repo path. huggingface.co's CDN
/// anycasts to a European edge from Switzerland; hf-mirror.com is the
/// community mirror. The app races them with a real sample download
/// and downloads from whichever is measurably faster on *this*
/// phone's *current* network (André's explicit requirement).
enum DownloadSource: String, CaseIterable, Sendable {
    case huggingFace
    case hfMirror

    var label: String {
        switch self {
        case .huggingFace: return "huggingface.co (HF CDN)"
        case .hfMirror: return "hf-mirror.com (mirror)"
        }
    }
    func url(for file: ModelCatalog.ModelFile) -> URL {
        switch self {
        case .huggingFace: return URL(string: "https://huggingface.co/\(file.repoPath)")!
        case .hfMirror: return URL(string: "https://hf-mirror.com/\(file.repoPath)")!
        }
    }
}

#if canImport(UIKit)
/// Lock-protected holder for a UIBackgroundTaskIdentifier so the
/// verify flow can begin/end it across queues without Swift 6
/// region-isolation complaints about a captured mutable var.
final class BGTaskGuard: @unchecked Sendable {
    private let lock = NSLock()
    private var id: UIBackgroundTaskIdentifier = .invalid
    func begin(name: String, onExpire: @escaping @Sendable () -> Void) {
        let newID = UIApplication.shared.beginBackgroundTask(withName: name) { [weak self] in
            onExpire()
            self?.end()
        }
        lock.withLock { id = newID }
    }
    func end() {
        let current: UIBackgroundTaskIdentifier = lock.withLock {
            let v = id
            id = .invalid
            return v
        }
        if current != .invalid { UIApplication.shared.endBackgroundTask(current) }
    }
}
#endif

/// Tracks one in-flight verification: progress, cancellation and the
/// watchdog's last-progress timestamp. Lock-protected; used from the
/// verify queue and the watchdog timer.
final class VerifySession: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelledFlag = false
    private var finishedFlag = false
    private(set) var bytesVerified: Int64 = 0
    private(set) var lastProgressAt = Date()
    let startedAt = Date()

    var isCancelled: Bool { lock.withLock { cancelledFlag } }
    var isFinished: Bool { lock.withLock { finishedFlag } }
    func cancel() { lock.withLock { cancelledFlag = true } }
    func finish() { lock.withLock { finishedFlag = true } }
    func progress(_ bytes: Int64) {
        lock.withLock { bytesVerified = bytes; lastProgressAt = Date() }
    }
    var idleSeconds: TimeInterval { lock.withLock { Date().timeIntervalSince(lastProgressAt) } }
}

/// Background, resumable, hash-verified downloads with source racing.
///
/// Build-3 verification rewrite (see CLAUDE-REVIEW-BUILD2.md):
/// the build-2 verifier looped `FileHandle.read(upToCount:)` inside
/// one GCD block with no autoreleasepool, so every chunk's buffer
/// stayed resident until the hash finished — memory grew to the full
/// file size (~2.5 GB), and with the increased-memory-limit
/// entitlement iOS starved the whole phone instead of killing the
/// app early. Verification now streams through a raw POSIX fd into
/// ONE reusable 1 MiB buffer (constant memory), reports progress,
/// is watchdog-guarded, and never deletes a file on a read error.
///
/// - Background URLSession: downloads continue while the app is
///   closed and are adopted again on relaunch (tasks carry their
///   file name in taskDescription so a relaunched app can map them).
/// - Completed downloads are staged as Models/<name>.verifying and
///   verified from there; a staged file found at launch is verified,
///   not re-downloaded.
/// - Per-file state persisted (throttled/coalesced) to
///   Models/download-state.json.
/// - A file counts as downloaded only with a matching size AND a
///   `.sha256` marker written after a successful verification —
///   never on size alone.
final class Downloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    static let shared = Downloader()
    static let sessionIdentifier = "com.andrepato.personaspike.downloads"

    enum Status: Equatable, Sendable {
        case queued, downloading, verifying, paused, complete
        case failed(String)
    }

    struct State: Equatable, Sendable {
        var fileName: String
        var bytesWritten: Int64 = 0
        var totalBytes: Int64 = -1
        var startedAt: Date = Date()
        var status: Status = .queued
        var sourceLabel: String = ""
        var verifiedBytes: Int64 = 0
        var verifyStartedAt: Date?
        var fraction: Double {
            totalBytes > 0 ? min(1.0, Double(bytesWritten) / Double(totalBytes)) : 0
        }
        var verifyFraction: Double {
            totalBytes > 0 ? min(1.0, Double(verifiedBytes) / Double(totalBytes)) : 0
        }
        var elapsed: TimeInterval { Date().timeIntervalSince(startedAt) }
        var verifyElapsed: TimeInterval { verifyStartedAt.map { Date().timeIntervalSince($0) } ?? 0 }
    }

    struct RaceResult: Sendable {
        var source: DownloadSource
        var bytesPerSecond: Double
        var perSource: [DownloadSource: Double]  // measured B/s, -1 = failed
    }

    var onStateChange: (@Sendable (State) -> Void)?
    var onRaceResult: (@Sendable (RaceResult) -> Void)?

    private let lock = NSLock()
    private var states: [String: State] = [:]
    private var taskToFile: [Int: String] = [:]
    private var queue: [ModelCatalog.ModelFile] = []
    private var activeFile: String?
    private var resumeStore: [String: Data] = [:]
    private var backgroundCompletionHandler: (() -> Void)?
    private var session: URLSession!

    // Verification bookkeeping.
    private let verifyQueue = DispatchQueue(label: "personaspike.verify", qos: .userInitiated)
    private var verifySessions: [String: VerifySession] = [:]
    private var verifyingFile: String?

    // UI-notify + persist throttling.
    private var lastNotifyAt: [String: Date] = [:]
    private var lastNotifyBytes: [String: Int64] = [:]
    private var lastNotifyStatus: [String: Status] = [:]
    private let persistQueue = DispatchQueue(label: "personaspike.persist")
    private var persistDirty = false
    private var persistScheduled = false

    /// User's manual override (nil = use race winner / default HF).
    var sourceOverride: DownloadSource? {
        get { UserDefaults.standard.string(forKey: "downloadSourceOverride").flatMap(DownloadSource.init(rawValue:)) }
        set { UserDefaults.standard.set(newValue?.rawValue, forKey: "downloadSourceOverride") }
    }
    private(set) var lastRace: RaceResult?

    override init() {
        super.init()
        #if os(iOS)
        let config = URLSessionConfiguration.background(withIdentifier: Self.sessionIdentifier)
        #else
        let config = URLSessionConfiguration.default
        #endif
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        loadPersisted()
        cleanOrphanedTempFiles()
        // Re-adopt any tasks the system kept running while we were gone.
        // Tasks carry their file name in taskDescription, so the map
        // can be rebuilt even after a cold relaunch.
        session.getAllTasks { [weak self] tasks in
            guard let self else { return }
            self.lock.lock()
            for task in tasks {
                guard let name = task.taskDescription ?? self.taskToFile[task.taskIdentifier] else { continue }
                self.taskToFile[task.taskIdentifier] = name
                if self.states[name] == nil, let file = ModelCatalog.file(named: name) {
                    self.states[name] = State(fileName: name, totalBytes: file.size)
                }
                self.states[name]?.status = .downloading
                if task is URLSessionDownloadTask { self.activeFile = name }
            }
            self.lock.unlock()
        }
        // Recover staged-but-unverified files (e.g. the app was
        // killed during verification): verify them, don't re-download.
        recoverStagedFiles()
    }

    func setBackgroundCompletionHandler(_ handler: @escaping () -> Void) {
        lock.lock()
        backgroundCompletionHandler = handler
        let verifying = verifyingFile != nil
        lock.unlock()
        // If a verification is running, the handler is flushed when
        // it finishes; otherwise call it straight away.
        if !verifying { flushBackgroundCompletionHandler() }
    }

    private func flushBackgroundCompletionHandler() {
        let handler = lock.withLock { () -> (() -> Void)? in
            let h = backgroundCompletionHandler
            backgroundCompletionHandler = nil
            return h
        }
        handler?()
    }

    // MARK: - Source racing

    /// Probe each source with a ranged sample download (first 8 MB)
    /// of the given file and measure real throughput. The winner is
    /// persisted and reported. Call before the first big download.
    func raceSources(sampleFile: ModelCatalog.ModelFile) async -> RaceResult {
        if let override = sourceOverride {
            let result = RaceResult(source: override, bytesPerSecond: 0, perSource: [:])
            lock.withLock { lastRace = result }
            RunLog.shared.log("SOURCE: manual override → \(override.label)")
            onRaceResult?(result)
            return result
        }
        var measured: [DownloadSource: Double] = [:]
        for source in DownloadSource.allCases {
            measured[source] = await Self.probe(url: source.url(for: sampleFile))
            let mbps = (measured[source] ?? -1) / 1_000_000
            RunLog.shared.log(String(format: "SOURCE PROBE: %@ → %@", source.label,
                                     mbps >= 0 ? String(format: "%.2f MB/s", mbps) : "FAILED"))
        }
        let winner = measured.max { ($0.value) < ($1.value) }?.key ?? .huggingFace
        let result = RaceResult(source: winner, bytesPerSecond: measured[winner] ?? 0, perSource: measured)
        lock.withLock { lastRace = result }
        UserDefaults.standard.set(winner.rawValue, forKey: "downloadSourceWinner")
        RunLog.shared.log("SOURCE WINNER: \(winner.label) at \(String(format: "%.2f", result.bytesPerSecond / 1_000_000)) MB/s")
        onRaceResult?(result)
        return result
    }

    private static func probe(url: URL) async -> Double {
        var request = URLRequest(url: url)
        request.setValue("bytes=0-8388607", forHTTPHeaderField: "Range")
        let start = Date()
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode), data.count > 100_000 else {
                return -1
            }
            let seconds = max(0.05, Date().timeIntervalSince(start))
            return Double(data.count) / seconds
        } catch {
            return -1
        }
    }

    func activeSource() -> DownloadSource {
        if let override = sourceOverride { return override }
        if let winner = UserDefaults.standard.string(forKey: "downloadSourceWinner"),
           let source = DownloadSource(rawValue: winner) { return source }
        return .huggingFace
    }

    // MARK: - Queue

    func state(for fileName: String) -> State? { lock.withLock { states[fileName] } }
    func allStates() -> [State] { lock.withLock { states.values.sorted { $0.fileName < $1.fileName } } }

    static func stagedURL(for file: ModelCatalog.ModelFile) -> URL {
        AppFiles.modelsDir.appendingPathComponent(file.fileName + ".verifying")
    }
    static func markerURL(for file: ModelCatalog.ModelFile) -> URL {
        AppFiles.modelsDir.appendingPathComponent(file.fileName + ".sha256")
    }

    /// Enqueue a file. Resolution order:
    /// 1. Already installed + marker-verified → complete.
    /// 2. Full-size installed file without a marker (e.g. left by
    ///    build 2) → verify it in place, no re-download.
    /// 3. Staged `.verifying` file with the right size → verify it.
    /// 4. Otherwise download (free-space gated, exact shortfall).
    @discardableResult
    func enqueue(_ file: ModelCatalog.ModelFile) -> Int64? {
        if AppFiles.isDownloaded(file) {
            update(file.fileName) { $0.status = .complete; $0.bytesWritten = file.size; $0.totalBytes = file.size }
            return nil
        }
        let finalURL = AppFiles.modelURL(file)
        if Self.fileSize(finalURL) == file.size {
            RunLog.shared.log("VERIFY-IN-PLACE \(file.fileName): full-size file without marker — verifying, no re-download")
            startVerification(file: file, staged: finalURL, installToFinal: false)
            return nil
        }
        let staged = Self.stagedURL(for: file)
        if let stagedSize = Self.fileSize(staged) {
            if stagedSize == file.size {
                RunLog.shared.log("VERIFY-STAGED \(file.fileName): staged file found — verifying, no re-download")
                startVerification(file: file, staged: staged, installToFinal: true)
                return nil
            }
            RunLog.shared.log("STAGED \(file.fileName): wrong size (\(stagedSize) != \(file.size)) — deleting")
            try? FileManager.default.removeItem(at: staged)
        }
        // Free-space gate. Bytes already on disk only count when
        // resume data actually exists for this file.
        let existing = lock.withLock { resumeStore[file.fileName] != nil ? (states[file.fileName]?.bytesWritten ?? 0) : 0 }
        let needed = file.size - existing
        let free = AppFiles.freeBytes()
        if free >= 0 && needed > free - 250_000_000 {
            let shortfall = needed - (free - 250_000_000)
            update(file.fileName) { $0.status = .failed("Not enough free space: need \(AppFiles.formatBytes(needed)), short by \(AppFiles.formatBytes(shortfall))") }
            RunLog.shared.log("DOWNLOAD REFUSED \(file.fileName): short by \(shortfall) bytes")
            return shortfall
        }
        lock.lock()
        if !queue.contains(where: { $0.fileName == file.fileName }) && activeFile != file.fileName {
            queue.append(file)
        }
        if states[file.fileName] == nil {
            states[file.fileName] = State(fileName: file.fileName, totalBytes: file.size)
        }
        lock.unlock()
        persist()
        pump()
        return nil
    }

    private func pump() {
        lock.lock()
        guard activeFile == nil, !queue.isEmpty else { lock.unlock(); return }
        let file = queue.removeFirst()
        activeFile = file.fileName
        let resume = resumeStore[file.fileName]
        lock.unlock()

        let source = activeSource()
        update(file.fileName) {
            $0.status = .downloading
            $0.totalBytes = file.size
            $0.sourceLabel = source.label
            if $0.bytesWritten == 0 { $0.startedAt = Date() }
        }
        RunLog.shared.log("DOWNLOAD START: \(file.fileName) from \(source.label)\(resume != nil ? " (resuming)" : "")")
        let task: URLSessionDownloadTask
        if let resume {
            task = session.downloadTask(withResumeData: resume)
        } else {
            task = session.downloadTask(with: source.url(for: file))
        }
        task.taskDescription = file.fileName
        lock.withLock { taskToFile[task.taskIdentifier] = file.fileName }
        task.resume()
    }

    private func update(_ fileName: String, _ mutate: (inout State) -> Void) {
        lock.lock()
        if states[fileName] == nil { states[fileName] = State(fileName: fileName) }
        let oldStatus = states[fileName]!.status
        mutate(&states[fileName]!)
        let snapshot = states[fileName]!
        lock.unlock()
        // Throttle progress-only UI notifications: at most one per
        // 250 ms AND per 0.5% of movement. Status changes always go.
        let now = Date()
        var shouldNotify = snapshot.status != oldStatus
        if !shouldNotify {
            let lastAt = lastNotifyAt[fileName] ?? .distantPast
            let lastBytes = lastNotifyBytes[fileName] ?? Int64.min
            let moved = abs(snapshot.bytesWritten - lastBytes)
            let verifyMoved = abs(snapshot.verifiedBytes - (lastNotifyBytes[fileName + "#v"] ?? Int64.min))
            let threshold = max(Int64(1), snapshot.totalBytes / 200)
            if now.timeIntervalSince(lastAt) >= 0.25 && (moved >= threshold || verifyMoved >= threshold) {
                shouldNotify = true
            }
        }
        if shouldNotify {
            lastNotifyAt[fileName] = now
            lastNotifyBytes[fileName] = snapshot.bytesWritten
            lastNotifyBytes[fileName + "#v"] = snapshot.verifiedBytes
            lastNotifyStatus[fileName] = snapshot.status
            onStateChange?(snapshot)
        }
    }

    private func fileName(for task: URLSessionTask) -> String? {
        lock.withLock { taskToFile[task.taskIdentifier] } ?? task.taskDescription
    }

    // MARK: - URLSessionDownloadDelegate

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        guard let name = fileName(for: downloadTask) else { return }
        update(name) {
            $0.bytesWritten = totalBytesWritten
            if totalBytesExpectedToWrite > 0 { $0.totalBytes = totalBytesExpectedToWrite }
        }
        schedulePersist()
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        guard let name = fileName(for: downloadTask),
              let file = ModelCatalog.file(named: name) else { return }
        // The temp file dies when this callback returns — move first.
        // Stage inside Models/ so a kill during verification leaves a
        // recoverable file, not an orphan in tmp/.
        let staged = Self.stagedURL(for: file)
        try? FileManager.default.removeItem(at: staged)
        do {
            try FileManager.default.moveItem(at: location, to: staged)
        } catch {
            finishWithFailure(name, "could not stage download: \(error.localizedDescription)")
            return
        }
        startVerification(file: file, staged: staged, installToFinal: true)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error, let name = fileName(for: task) else { return }
        let nsError = error as NSError
        if let resume = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
            lock.withLock { resumeStore[name] = resume }
            RunLog.shared.log("DOWNLOAD PAUSED \(name): \(nsError.localizedDescription) (resume data saved)")
            update(name) { $0.status = .paused }
        } else {
            RunLog.shared.log("DOWNLOAD FAILED \(name): \(nsError.localizedDescription)")
            update(name) { $0.status = .failed(nsError.localizedDescription) }
        }
        persist()
        lock.withLock { if activeFile == name { activeFile = nil } }
        pump()
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        // If verification is still running, the handler is flushed
        // when it finishes (see setBackgroundCompletionHandler) so
        // the system doesn't suspend us mid-hash.
        let verifying = lock.withLock { verifyingFile != nil }
        if !verifying { flushBackgroundCompletionHandler() }
    }

    private func finishWithFailure(_ name: String, _ message: String) {
        update(name) { $0.status = .failed(message) }
        lock.withLock { if activeFile == name { activeFile = nil } }
        pump()
    }

    // MARK: - Verification (constant-memory streaming hash)

    private func startVerification(file: ModelCatalog.ModelFile, staged: URL, installToFinal: Bool) {
        let name = file.fileName
        // Cheap definite-mismatch check before hashing anything.
        if Self.fileSize(staged) != file.size {
            RunLog.shared.log("VERIFY \(name): size mismatch — deleting staged file")
            try? FileManager.default.removeItem(at: staged)
            finishWithFailure(name, "Downloaded file has the wrong size — deleted, tap to retry")
            return
        }
        let headroom = os_proc_available_memory()
        RunLog.shared.log("VERIFY START \(name): \(AppFiles.formatBytes(file.size)), memory headroom \(AppFiles.formatBytes(Int64(headroom)))")
        if headroom < 300_000_000 {
            RunLog.shared.log("VERIFY REFUSED \(name): only \(headroom) bytes of memory headroom (< 300 MB) — file kept")
            update(name) { $0.status = .failed("Not enough memory headroom to verify safely — close other apps and tap Download to retry verification") }
            lock.withLock { if activeFile == name { activeFile = nil } }
            pump()
            return
        }
        let session = VerifySession()
        lock.withLock {
            verifySessions[name] = session
            verifyingFile = name
            if activeFile == nil { activeFile = name }
        }
        update(name) {
            $0.status = .verifying
            $0.bytesWritten = file.size
            $0.totalBytes = file.size
            $0.verifiedBytes = 0
            $0.verifyStartedAt = Date()
        }
        persist()
        startVerifyWatchdog(name: name, session: session)
        #if canImport(UIKit)
        let bgGuard = BGTaskGuard()
        bgGuard.begin(name: "PersonaSpike verify \(name)") {
            RunLog.shared.log("VERIFY \(name): background grace expired — cancelling hash (file kept)")
            session.cancel()
        }
        #endif
        verifyQueue.async { [weak self] in
            guard let self else { return }
            let started = Date()
            var digest: String?
            var readError: String?
            do {
                digest = try Self.sha256Streaming(of: staged, totalBytes: file.size,
                                                  progress: { bytes in
                                                      session.progress(bytes)
                                                      self.update(name) { $0.verifiedBytes = bytes }
                                                  },
                                                  isCancelled: { session.isCancelled })
            } catch let error as VerifyError {
                readError = error.description
            } catch {
                readError = error.localizedDescription
            }
            session.finish()
            let seconds = Date().timeIntervalSince(started)
            RunLog.shared.sampleMemory()
            #if canImport(UIKit)
            bgGuard.end()
            #endif

            self.lock.withLock {
                self.verifySessions[name] = nil
                if self.verifyingFile == name { self.verifyingFile = nil }
                if self.activeFile == name { self.activeFile = nil }
                self.resumeStore[name] = nil
            }

            if let readError {
                // Interrupted/failed read: KEEP the file. Deleting a
                // good multi-GB download on a transient error (the
                // build-2 behaviour) is never right.
                let cancelled = session.isCancelled
                RunLog.shared.log("VERIFY \(cancelled ? "CANCELLED" : "INTERRUPTED") \(name) after \(String(format: "%.1f", seconds))s: \(readError) — file kept at \(staged.lastPathComponent)")
                self.update(name) {
                    $0.status = .failed(cancelled
                        ? "Verification stopped — tap Download to verify again (no re-download needed)"
                        : "Verify interrupted (\(readError)) — tap Download to retry verification")
                }
                self.persist()
                self.flushBackgroundCompletionHandler()
                self.pump()
                return
            }

            if digest == file.sha256 {
                do {
                    if installToFinal {
                        let dest = AppFiles.modelURL(file)
                        try? FileManager.default.removeItem(at: dest)
                        try FileManager.default.moveItem(at: staged, to: dest)
                    }
                    Self.writeMarker(for: file)
                    RunLog.shared.log("VERIFIED \(name): SHA-256 OK in \(String(format: "%.1f", seconds))s (peak footprint so far \(AppFiles.formatBytes(RunLog.shared.peakMemoryBytes)))")
                    self.update(name) { $0.status = .complete; $0.verifiedBytes = file.size }
                } catch {
                    RunLog.shared.log("VERIFY \(name): hash OK but install failed: \(error.localizedDescription) — file kept")
                    self.update(name) { $0.status = .failed("Verified OK but could not install file: \(error.localizedDescription)") }
                }
            } else {
                // A COMPLETE read produced a different hash — only
                // now is deletion justified.
                try? FileManager.default.removeItem(at: staged)
                if !installToFinal { try? FileManager.default.removeItem(at: AppFiles.modelURL(file)) }
                RunLog.shared.log("SHA-256 MISMATCH \(name): got \(digest ?? "nil") after full read — file deleted")
                self.update(name) { $0.status = .failed("SHA-256 mismatch — file deleted, tap to retry") }
            }
            self.persist()
            self.flushBackgroundCompletionHandler()
            self.pump()
        }
    }

    /// Watchdog: if the hash makes no progress for 30 s, cancel it
    /// and fail openly — a verification must never sit silent/frozen.
    private func startVerifyWatchdog(name: String, session: VerifySession) {
        func tick() {
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 5) {
                if session.isFinished { return }
                if session.idleSeconds > 30 {
                    RunLog.shared.log("VERIFY WATCHDOG \(name): no progress for \(Int(session.idleSeconds))s — cancelling (file kept)")
                    session.cancel()
                    return
                }
                tick()
            }
        }
        tick()
    }

    enum VerifyError: Error, CustomStringConvertible {
        case cancelled
        case openFailed(Int32)
        case readFailed(Int32)
        var description: String {
            switch self {
            case .cancelled: return "cancelled"
            case .openFailed(let e): return "open failed (errno \(e))"
            case .readFailed(let e): return "read failed (errno \(e))"
            }
        }
    }

    /// Constant-memory SHA-256: raw POSIX fd, F_NOCACHE (bypasses the
    /// system file cache), ONE reusable 1 MiB buffer, no Foundation
    /// `Data` in the loop — resident memory stays ~1 MiB regardless
    /// of file size. Throws on any read error (never treats an error
    /// as EOF), reports progress every 16 MiB, checks cancellation
    /// per chunk.
    static func sha256Streaming(of url: URL, totalBytes: Int64,
                                progress: @escaping @Sendable (Int64) -> Void,
                                isCancelled: @escaping @Sendable () -> Bool) throws -> String {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw VerifyError.openFailed(errno) }
        defer { close(fd) }
        #if canImport(Darwin)
        _ = fcntl(fd, F_NOCACHE, 1)
        #endif
        var hasher = SHA256()
        let capacity = 1 << 20
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: capacity, alignment: 16)
        defer { buffer.deallocate() }
        var readTotal: Int64 = 0
        var lastProgress: Int64 = 0
        while true {
            if isCancelled() { throw VerifyError.cancelled }
            let n = read(fd, buffer.baseAddress, capacity)
            if n < 0 {
                if errno == EINTR { continue }
                throw VerifyError.readFailed(errno)
            }
            if n == 0 { break }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(start: buffer.baseAddress, count: n))
            readTotal += Int64(n)
            if readTotal - lastProgress >= 16_777_216 {
                lastProgress = readTotal
                progress(readTotal)
            }
        }
        progress(readTotal)
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Back-compat wrapper (streaming; same constant-memory path).
    static func sha256(of url: URL) -> String? {
        try? sha256Streaming(of: url, totalBytes: 0, progress: { _ in }, isCancelled: { false })
    }

    static func fileSize(_ url: URL) -> Int64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int64 else { return nil }
        return size
    }

    static func writeMarker(for file: ModelCatalog.ModelFile) {
        let marker = "\(file.sha256)\n\(file.size)\n"
        try? marker.write(to: markerURL(for: file), atomically: true, encoding: .utf8)
    }

    private func cleanOrphanedTempFiles() {
        let tmp = FileManager.default.temporaryDirectory
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: tmp.path) else { return }
        for item in items where item.hasPrefix("dl-") {
            try? FileManager.default.removeItem(at: tmp.appendingPathComponent(item))
            RunLog.shared.log("CLEANUP: removed orphaned temp download \(item)")
        }
    }

    private func recoverStagedFiles() {
        for file in ModelCatalog.all {
            let staged = Self.stagedURL(for: file)
            guard let size = Self.fileSize(staged) else { continue }
            if size == file.size {
                RunLog.shared.log("RECOVERY: staged \(file.fileName) found at launch — verifying instead of re-downloading")
                update(file.fileName) { $0.status = .verifying; $0.totalBytes = file.size; $0.bytesWritten = file.size }
                startVerification(file: file, staged: staged, installToFinal: true)
            } else {
                RunLog.shared.log("RECOVERY: staged \(file.fileName) has wrong size (\(size)) — deleting")
                try? FileManager.default.removeItem(at: staged)
            }
        }
    }

    // MARK: - Persistence (coalesced; never per-callback)

    private struct Persisted: Codable {
        var bytes: [String: Int64]
        var resume: [String: Data]
        var verifying: [String] = []

        init(bytes: [String: Int64], resume: [String: Data], verifying: [String]) {
            self.bytes = bytes
            self.resume = resume
            self.verifying = verifying
        }
        // Build-2 state files have no `verifying` key — tolerate it.
        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            bytes = try c.decode([String: Int64].self, forKey: .bytes)
            resume = try c.decode([String: Data].self, forKey: .resume)
            verifying = try c.decodeIfPresent([String].self, forKey: .verifying) ?? []
        }
    }

    private var stateFileURL: URL { AppFiles.modelsDir.appendingPathComponent("download-state.json") }

    private func persist() {
        lock.lock()
        persistDirty = true
        lock.unlock()
        writePersisted()
    }

    /// Coalesced persist for high-frequency callers (didWriteData):
    /// marks dirty and writes at most once every 2 s.
    private func schedulePersist() {
        lock.lock()
        persistDirty = true
        if persistScheduled { lock.unlock(); return }
        persistScheduled = true
        lock.unlock()
        persistQueue.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self else { return }
            self.lock.withLock { self.persistScheduled = false }
            self.writePersisted()
        }
    }

    private func writePersisted() {
        lock.lock()
        guard persistDirty else { lock.unlock(); return }
        persistDirty = false
        let snapshot = Persisted(
            bytes: states.mapValues { $0.bytesWritten },
            resume: resumeStore,
            verifying: states.filter { $0.value.status == .verifying }.map { $0.key })
        lock.unlock()
        if let data = try? JSONEncoder().encode(snapshot) {
            persistQueue.async { try? data.write(to: self.stateFileURL, options: .atomic) }
        }
    }

    private func loadPersisted() {
        guard let data = try? Data(contentsOf: stateFileURL),
              let decoded = try? JSONDecoder().decode(Persisted.self, from: data) else { return }
        lock.lock()
        resumeStore = decoded.resume
        for (name, bytes) in decoded.bytes where bytes > 0 {
            guard let file = ModelCatalog.file(named: name) else { continue }
            var state = State(fileName: name, bytesWritten: bytes, totalBytes: file.size)
            if AppFiles.isDownloaded(file) {
                state.status = .complete
                state.bytesWritten = file.size
            } else if decoded.verifying.contains(name), Self.fileSize(Self.stagedURL(for: file)) == file.size {
                state.status = .verifying  // recoverStagedFiles() will drive it
            } else {
                state.status = .paused
            }
            states[name] = state
        }
        lock.unlock()
    }
}
