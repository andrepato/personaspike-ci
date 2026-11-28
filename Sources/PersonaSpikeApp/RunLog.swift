import Foundation
#if canImport(UIKit)
import UIKit
#endif
#if canImport(MetricKit)
import MetricKit
#endif

/// Append-only on-disk run log — the spike's evidence. Every entry is
/// timestamped (wall clock + elapsed since run start), flushed to
/// disk immediately, and the file is viewable + shareable in-app.
final class RunLog: @unchecked Sendable {
    static let shared = RunLog()

    private let lock = NSLock()
    private var runStart: Date?
    private var peakFootprint: Int64 = 0

    // Build-3 fix: build 2 opened a fresh FileHandle per line and
    // used the old seekToEndOfFile()/write(_:) API, which raises an
    // uncatchable Objective-C exception on I/O errors (e.g. a full
    // disk right after a 2.5 GB download) — crashing the logger's
    // caller. Now: one persistent handle on a serial queue, throwing
    // Swift APIs, errors swallowed (a lost log line beats a crash),
    // and rotation at ~2 MB.
    private let ioQueue = DispatchQueue(label: "personaspike.runlog")
    private var handle: FileHandle?
    private var linesSinceRotationCheck = 0

    private init() {}

    func beginRun(_ title: String) {
        lock.withLock { runStart = Date(); peakFootprint = 0 }
        log("=== RUN START: \(title)")
        log("device tier: \(DeviceTier.current().label), available memory: \(os_proc_available_memory()) bytes")
        #if canImport(UIKit)
        log("low power mode: \(ProcessInfo.processInfo.isLowPowerModeEnabled ? "ON — warn user" : "off")")
        log("thermal state: \(Self.thermalName(ProcessInfo.processInfo.thermalState))")
        #endif
    }

    func endRun(_ note: String) {
        sampleMemory()
        log("=== RUN END: \(note) (peak footprint \(AppFiles.formatBytes(peakFootprint)))")
        lock.withLock { runStart = nil }
    }

    func log(_ message: String) {
        let now = Date()
        let elapsed: String = lock.withLock {
            guard let start = runStart else { return "      " }
            return String(format: "%7.1fs", now.timeIntervalSince(start))
        }
        let stamp = Self.formatter.string(from: now)
        let line = "[\(stamp) \(elapsed)] \(message)\n"
        guard let data = line.data(using: .utf8) else { return }
        ioQueue.sync {
            do {
                if handle == nil {
                    let url = AppFiles.runLogURL
                    if !FileManager.default.fileExists(atPath: url.path) {
                        FileManager.default.createFile(atPath: url.path, contents: nil)
                    }
                    handle = try FileHandle(forWritingTo: url)
                    try handle?.seekToEnd()
                }
                try handle?.write(contentsOf: data)
                linesSinceRotationCheck += 1
                if linesSinceRotationCheck >= 200 {
                    linesSinceRotationCheck = 0
                    rotateIfNeeded()
                }
            } catch {
                // Disk full or handle broken: drop the handle (next
                // line retries) and drop this line — never crash.
                try? handle?.close()
                handle = nil
            }
        }
        #if DEBUG
        print(line, terminator: "")
        #endif
    }

    /// Keep the log bounded: at ~2 MB, move it aside (one generation)
    /// and start fresh, so readAll() in the log sheet stays cheap.
    private func rotateIfNeeded() {
        let url = AppFiles.runLogURL
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int64, size > 2_000_000 else { return }
        try? handle?.close()
        handle = nil
        let old = url.appendingPathExtension("old")
        try? FileManager.default.removeItem(at: old)
        try? FileManager.default.moveItem(at: url, to: old)
    }

    /// Current phys_footprint (the number jetsam watches), or -1.
    static func footprintBytes() -> Int64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Int64(info.phys_footprint) : -1
    }

    /// Sample current phys_footprint and fold it into the peak.
    func sampleMemory() {
        let fp = Self.footprintBytes()
        if fp >= 0 {
            lock.withLock { peakFootprint = max(peakFootprint, fp) }
        }
    }

    /// Build 4: log a stage-boundary memory line — footprint now,
    /// headroom left before jetsam, and the run's peak so far. The
    /// text stage previously logged NO memory lines at all, so a
    /// mid-generation death left no evidence of where it died.
    func mem(_ tag: String) {
        sampleMemory()
        log("MEM \(tag): footprint=\(AppFiles.formatBytes(Self.footprintBytes())) "
            + "avail=\(AppFiles.formatBytes(Int64(os_proc_available_memory()))) "
            + "peak=\(AppFiles.formatBytes(peakMemoryBytes))")
    }

    var peakMemoryBytes: Int64 { lock.withLock { peakFootprint } }

    func readAll() -> String {
        (try? String(contentsOf: AppFiles.runLogURL, encoding: .utf8)) ?? "(log is empty)"
    }

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static let formatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
}

#if canImport(MetricKit)
/// Build 4: MetricKit delivers the PREVIOUS launch's crash and
/// exit diagnostics on this launch — the only crash evidence
/// available without a Mac/Xcode attach. A SIGABRT payload with
/// ggml frames means an abort (e.g. missing Metal pipeline); a
/// memory-limit exit in the exit metric means jetsam (which leaves
/// no crash payload at all). Both are written into the run log.
final class MetricSubscriber: NSObject, MXMetricManagerSubscriber, @unchecked Sendable {
    static let shared = MetricSubscriber()

    func start() {
        MXMetricManager.shared.add(self)
    }

    func didReceive(_ payloads: [MXDiagnosticPayload]) {
        for payload in payloads {
            if let crashes = payload.crashDiagnostics, !crashes.isEmpty {
                for crash in crashes {
                    let json = String(data: crash.jsonRepresentation(), encoding: .utf8) ?? ""
                    RunLog.shared.log("METRICKIT CRASH (previous launch): signal=\(String(describing: crash.signal)) exceptionType=\(String(describing: crash.exceptionType)) exceptionCode=\(String(describing: crash.exceptionCode))")
                    RunLog.shared.log("METRICKIT CRASH STACK (truncated): \(String(json.prefix(1500)))")
                }
            }
            if let hangs = payload.hangDiagnostics, !hangs.isEmpty {
                RunLog.shared.log("METRICKIT: \(hangs.count) hang diagnostic(s) from previous launch")
            }
            if let cpu = payload.cpuExceptionDiagnostics, !cpu.isEmpty {
                RunLog.shared.log("METRICKIT: \(cpu.count) CPU-exception diagnostic(s) from previous launch")
            }
            if let disk = payload.diskWriteExceptionDiagnostics, !disk.isEmpty {
                RunLog.shared.log("METRICKIT: \(disk.count) disk-write-exception diagnostic(s) from previous launch")
            }
        }
    }

    func didReceive(_ payloads: [MXMetricPayload]) {
        for payload in payloads where payload.applicationExitMetrics != nil {
            // Exit counts (memory-limit exits = jetsam evidence) are
            // inside the JSON; log it truncated rather than depend
            // on per-property names.
            let json = String(data: payload.jsonRepresentation(), encoding: .utf8) ?? ""
            if let range = json.range(of: "applicationExitMetrics") {
                RunLog.shared.log("METRICKIT EXITS: \(String(json[range.lowerBound...].prefix(600)))")
            }
        }
    }
}
#endif

/// Installs observers for app-state transitions + thermal changes so
/// the log records exactly what the system did to the app mid-run.
final class LifecycleObserver: NSObject, @unchecked Sendable {
    static let shared = LifecycleObserver()
    private var started = false

    func start() {
        #if canImport(MetricKit)
        MetricSubscriber.shared.start()
        #endif
        #if canImport(UIKit)
        guard !started else { return }
        started = true
        let nc = NotificationCenter.default
        nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: nil) { _ in
            RunLog.shared.log("APP STATE: didEnterBackground")
        }
        nc.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil, queue: nil) { _ in
            RunLog.shared.log("APP STATE: willEnterForeground")
        }
        nc.addObserver(forName: UIApplication.didBecomeActiveNotification, object: nil, queue: nil) { _ in
            RunLog.shared.log("APP STATE: didBecomeActive")
        }
        nc.addObserver(forName: UIApplication.willResignActiveNotification, object: nil, queue: nil) { _ in
            RunLog.shared.log("APP STATE: willResignActive")
        }
        nc.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) { _ in
            RunLog.shared.log("THERMAL: now \(RunLog.thermalName(ProcessInfo.processInfo.thermalState))")
        }
        nc.addObserver(forName: .NSProcessInfoPowerStateDidChange, object: nil, queue: nil) { _ in
            RunLog.shared.log("POWER: low power mode now \(ProcessInfo.processInfo.isLowPowerModeEnabled ? "ON" : "off")")
        }
        #endif
    }
}
