import Foundation
import CLlama

// MARK: - C callback
//
// C function pointers can only be formed from global functions or closure
// literals that capture nothing, so this lives at file scope (the proven
// Perotta pattern). `userData` is an unretained `TokenSink`.

private func agentTokenHandler(_ piece: UnsafePointer<CChar>?, _ pieceLen: Int, _ userData: UnsafeMutableRawPointer?) -> Bool {
    guard let userData else { return false }
    let sink = Unmanaged<TokenSink>.fromOpaque(userData).takeUnretainedValue()
    guard let piece, pieceLen > 0 else { return !sink.isCancelled }
    return sink.append(piece, count: pieceLen)
}

/// Build 4: llama.cpp/ggml log lines (WARN+ plus buffer-size INFO,
/// filtered in the C trampoline) land in the on-disk run log. Build 3
/// never installed this callback, so ggml's own errors — including
/// the Metal compute-buffer size — went only to stderr and were lost.
private func personaGGMLLogHandler(_ level: Int32, _ text: UnsafePointer<CChar>?) {
    guard let text else { return }
    let line = String(cString: text).trimmingCharacters(in: .whitespacesAndNewlines)
    if !line.isEmpty { RunLog.shared.log("GGML[\(level)] \(line)") }
}

/// Build 6: load-stage breadcrumbs from inside llama_wrapper_init.
/// Build 5 died inside init with no log line able to say where; each
/// stage boundary now leaves a MEM line (footprint + avail), so a
/// future death in the load path is bracketed to one sub-stage.
private func personaLoadStageHandler(_ stage: Int32, _ userData: UnsafeMutableRawPointer?) {
    let name: String
    switch Int(stage) {
    case LLAMA_WRAPPER_STAGE_INIT_BEGIN: name = "INIT BEGIN"
    case LLAMA_WRAPPER_STAGE_MODEL_LOADED: name = "MODEL LOADED"
    case LLAMA_WRAPPER_STAGE_CTX_BEGIN: name = "CTX BEGIN"
    case LLAMA_WRAPPER_STAGE_CTX_CREATED: name = "CTX CREATED"
    case LLAMA_WRAPPER_STAGE_INIT_DONE: name = "INIT DONE"
    default: name = "STAGE \(stage)"
    }
    RunLog.shared.mem("LLM LOAD STAGE \(name)")
}

/// Build 6: tensor-load progress, throttled to quartiles — brackets
/// the model-load sub-stage itself (the vocab warning at 0.4 s was
/// build 5's last line; the next line now says how far tensors got).
private final class LoadProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var lastQuartile = 0
    func note(_ progress: Float) {
        let quartile = Int(progress * 4)
        let crossed: Int = lock.withLock {
            guard quartile > lastQuartile else { return -1 }
            lastQuartile = quartile
            return quartile
        }
        if crossed >= 0 {
            RunLog.shared.mem("LLM LOAD PROGRESS \(crossed * 25)%")
        }
    }
}

private func personaLoadProgressHandler(_ progress: Float, _ userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    Unmanaged<LoadProgressBox>.fromOpaque(userData).takeUnretainedValue().note(progress)
}

/// Accumulates generated token pieces; stops generation early if the
/// model starts writing the next turn's header itself.
private final class TokenSink: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: [UInt8] = []
    private var cancelled = false
    var onUpdate: (@Sendable (String) -> Void)?
    /// Build 4: called (outside the lock) at token 1 and every 50
    /// tokens with the running count; return false to stop (used for
    /// the low-memory abort). One callback == one generated token.
    var onBreadcrumb: (@Sendable (Int) -> Bool)?
    /// Build 4: stop as soon as the accumulated text contains one
    /// complete balanced JSON object (the persona plan is done —
    /// anything after it is drift that costs memory-critical time).
    var stopOnBalancedJSON = false

    private var startDate: Date?
    private var firstTokenMs: Double = -1
    private(set) var tokenCount: Int = 0

    var isCancelled: Bool { lock.withLock { cancelled } }
    func cancel() { lock.withLock { cancelled = true } }

    func markStart() { lock.withLock { startDate = Date() } }
    var firstTokenLatencyMs: Double { lock.withLock { firstTokenMs } }

    /// Returns false to tell the C side to stop.
    func append(_ piece: UnsafePointer<CChar>, count: Int) -> Bool {
        lock.lock()
        if cancelled { lock.unlock(); return false }
        piece.withMemoryRebound(to: UInt8.self, capacity: count) { p in
            bytes.append(contentsOf: UnsafeBufferPointer(start: p, count: count))
        }
        tokenCount += 1
        let count1 = tokenCount
        if firstTokenMs < 0, let start = startDate {
            firstTokenMs = Date().timeIntervalSince(start) * 1000
        }
        let snapshot = Self.decodeCompleteUTF8(bytes)
        // The chat template ends the assistant turn with EOS, which the
        // wrapper honours; this is a belt-and-braces stop in case the
        // model emits the next turn's header as plain text.
        var stop = snapshot.contains("<|im_start|>")
        if !stop, stopOnBalancedJSON, snapshot.contains("}"),
           PersonaPlanParser.extractJSONObject(snapshot) != nil {
            stop = true
        }
        lock.unlock()
        if count1 == 1 || count1 % 50 == 0 {
            if let onBreadcrumb, !onBreadcrumb(count1) { stop = true }
        }
        if !stop { onUpdate?(snapshot) }
        return !stop
    }

    func snapshot() -> String {
        lock.withLock { Self.decodeCompleteUTF8(bytes) }
    }

    /// Decodes UTF-8, dropping a trailing incomplete multi-byte sequence
    /// (a character may be split across two token pieces).
    static func decodeCompleteUTF8(_ bytes: [UInt8]) -> String {
        var end = bytes.count
        var i = end - 1
        var continuation = 0
        while i >= 0 && continuation < 4 {
            let b = bytes[i]
            if b & 0b1100_0000 == 0b1000_0000 { // continuation byte
                continuation += 1
                i -= 1
                continue
            }
            let needed = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1
            if end - i < needed { end = i }
            break
        }
        if end < 0 { end = 0 }
        return String(decoding: bytes[0..<end], as: UTF8.self)
    }
}

/// One conversation turn for the engine.
struct ChatMessage: Sendable {
    var role: String
    var content: String
}

/// The result of one generation: full text + wrapper result code
/// (>= 0 tokens generated, < 0 a LLAMA_WRAPPER_ERR_* code) + the
/// Build-4 diagnostics (end reason, perf, memory low-water mark).
struct GenerationOutcome: Sendable {
    var text: String
    var code: Int32
    var endReason: String = "NONE"
    var nPromptTokens: Int32 = 0
    var promptMs: Double = 0
    var nGenerated: Int32 = 0
    var genMs: Double = 0
    var decodeRc: Int32 = 0
    var nCtx: Int32 = 0
    var nUbatch: Int32 = 0
    var minAvailBytes: Int64 = -1
    var firstTokenMs: Double = -1
    var lowMemoryStop: Bool = false

    static func endReasonName(_ raw: Int32) -> String {
        switch raw {
        case 1: return "EOG"
        case 2: return "MAX_TOKENS"
        case 3: return "CTX_FULL"
        case 4: return "CALLBACK"
        case 5: return "ABORTED"
        case 6: return "DECODE_ERROR"
        default: return "NONE"
        }
    }
}

/// Mutable per-generation stats shared with the token breadcrumb
/// closure (which runs synchronously on the inference queue).
private final class GenStats: @unchecked Sendable {
    var minAvail: Int = .max
    var lowMemory = false
}

/// Minimal streaming chat engine over the vendored llama.cpp wrapper.
/// All wrapper calls are serialised on one queue; `abort()` is the one
/// call that is safe from any thread.
final class LlamaEngine: @unchecked Sendable {
    private let queue = DispatchQueue(label: "personaspike.inference")
    private let handleLock = NSLock()
    private var handle: OpaquePointer?
    private var activeSink: TokenSink?

    /// Build 11 (Claude C9): how many times THIS process loaded the
    /// text model — the run log itself then decides whether LLM-stage
    /// state could have carried into the image stage (§2.5).
    private static let loadCountLock = NSLock()
    // Access is serialised by loadCountLock (Swift 6 checker cannot
    // see the lock, hence nonisolated(unsafe)).
    private nonisolated(unsafe) static var loadCount = 0
    static var loadsSinceLaunch: Int { loadCountLock.withLock { loadCount } }

    /// Build 11: the CLlama target's ggml build fingerprint — the
    /// other half of the dual-ggml collision evidence.
    static func ggmlDiag() -> String { String(cString: llama_wrapper_ggml_diag()) }

    var isLoaded: Bool { handleLock.withLock { handle != nil } }

    var usesMetal: Bool {
        handleLock.withLock { handle.map { llama_wrapper_uses_metal($0) } ?? false }
    }

    /// Build 4: whether the KV cache is Q8_0 (false = silent F16
    /// fallback happened at context creation, ~+270 MiB at 4096).
    var kvIsQ8: Bool {
        handleLock.withLock { handle.map { llama_wrapper_kv_is_q8($0) } ?? false }
    }

    /// Loads the GGUF at `path`. Blocking — call from a background thread.
    /// `ubatch` > 0 caps the micro-batch for memory-tight tiers.
    /// `cpuOnly` (build 6, compact tier): force a CPU load — the
    /// wrapper allocates no Metal weight buffers and ggml-metal's
    /// residency sets are disabled via its documented env switch, so
    /// the load peak carries no Metal wiring. Slower generation; the
    /// load is what has to fit.
    func load(path: String, contextSize: Int32, ubatch: Int32 = 0, cpuOnly: Bool = false) -> Bool {
        queue.sync {
            if handle != nil { return true }
            llama_wrapper_set_log_callback(personaGGMLLogHandler)
            llama_wrapper_set_ubatch(ubatch)
            if cpuOnly {
                setenv("GGML_METAL_NO_RESIDENCY", "1", 1)
                llama_wrapper_set_gpu_layers(0)
            } else {
                llama_wrapper_set_gpu_layers(-1)
            }
            // Bracket the load from inside init (build 6): stage
            // boundaries + tensor-load quartiles, each with a MEM line.
            let progressBox = LoadProgressBox()
            llama_wrapper_set_stage_callback(personaLoadStageHandler, nil)
            llama_wrapper_set_load_progress(personaLoadProgressHandler,
                                            Unmanaged.passUnretained(progressBox).toOpaque())
            let loaded: OpaquePointer? = path.withCString { llama_wrapper_init($0, contextSize) }
            llama_wrapper_set_load_progress(nil, nil)
            llama_wrapper_set_stage_callback(nil, nil)
            handleLock.withLock { handle = loaded }
            if loaded != nil {
                Self.loadCountLock.withLock { Self.loadCount += 1 }
            }
            return loaded != nil
        }
    }

    func unload() {
        queue.sync {
            if let h = handleLock.withLock({ handle }) {
                llama_wrapper_free(h)
                handleLock.withLock { handle = nil }
            }
        }
    }

    func abort() {
        // Build 4 (Claude review §7): hold the lock across the call —
        // request_abort only sets an atomic flag, and reading the
        // handle under the lock then calling outside it raced a
        // concurrent unload() freeing the handle.
        handleLock.withLock {
            if let h = handle { llama_wrapper_request_abort(h) }
        }
        handleLock.withLock { activeSink }?.cancel()
    }

    /// Formats `messages` (system first) with the model's chat template
    /// and generates up to `maxTokens`, streaming snapshots to `onPiece`.
    /// Blocking — call from a background thread.
    func generate(messages: [ChatMessage],
                  maxTokens: Int32 = 1024,
                  onTokenProgress: (@Sendable (Int) -> Void)? = nil,
                  onPiece: @escaping @Sendable (String) -> Void) -> GenerationOutcome {
        queue.sync {
            guard let h = handleLock.withLock({ handle }) else {
                return GenerationOutcome(text: "", code: -10)
            }
            guard let prompt = Self.formatChat(handle: h, messages: messages) else {
                return GenerationOutcome(text: "", code: -12)
            }
            let sink = TokenSink()
            sink.onUpdate = onPiece
            sink.stopOnBalancedJSON = true
            // Build 4 breadcrumbs: token 1 and every 50 tokens leave a
            // memory line in the run log (footprint + headroom + peak),
            // and generation aborts cleanly instead of being jetsam-
            // killed when headroom runs out.
            let stats = GenStats()
            sink.onBreadcrumb = { count in
                let avail = os_proc_available_memory()
                stats.minAvail = min(stats.minAvail, avail)
                RunLog.shared.mem("GEN tok \(count)")
                onTokenProgress?(count)
                if avail < 192 * 1024 * 1024 {
                    stats.lowMemory = true
                    RunLog.shared.log("GEN: LOW MEMORY at tok \(count) — stopping cleanly")
                    return false
                }
                return true
            }
            handleLock.withLock { activeSink = sink }
            defer { handleLock.withLock { activeSink = nil } }
            sink.markStart()
            let code: Int32 = withExtendedLifetime(sink) {
                prompt.withCString { cPrompt in
                    llama_wrapper_generate(
                        h, cPrompt, maxTokens, agentTokenHandler,
                        Unmanaged.passUnretained(sink).toOpaque())
                }
            }
            let perf = llama_wrapper_last_perf(h)
            var outcome = GenerationOutcome(text: sink.snapshot(), code: code)
            outcome.endReason = stats.lowMemory ? "LOW_MEMORY"
                : GenerationOutcome.endReasonName(perf.end_reason)
            outcome.nPromptTokens = perf.n_prompt_tokens
            outcome.promptMs = perf.prompt_ms
            outcome.nGenerated = perf.n_generated
            outcome.genMs = perf.gen_ms
            outcome.decodeRc = perf.last_decode_rc
            outcome.nCtx = perf.n_ctx
            outcome.nUbatch = perf.n_ubatch
            outcome.minAvailBytes = stats.minAvail == .max ? -1 : Int64(stats.minAvail)
            outcome.firstTokenMs = sink.firstTokenLatencyMs
            outcome.lowMemoryStop = stats.lowMemory
            return outcome
        }
    }

    /// Formats turns with the model's chat template (ChatML fallback) —
    /// the proven Perotta implementation.
    private static func formatChat(handle: OpaquePointer,
                                   messages: [ChatMessage]) -> String? {
        let rolePtrs = messages.map { strdup($0.role) }
        let contentPtrs = messages.map { strdup($0.content) }
        defer {
            rolePtrs.forEach { free($0) }
            contentPtrs.forEach { free($0) }
        }
        let roles: [UnsafePointer<CChar>?] = rolePtrs.map { $0.map { UnsafePointer($0) } }
        let contents: [UnsafePointer<CChar>?] = contentPtrs.map { $0.map { UnsafePointer($0) } }

        let textBytes = messages.reduce(0) { $0 + $1.role.utf8.count + $1.content.utf8.count }
        var capacity = Int32(clamping: textBytes * 2 + 1024)
        for _ in 0..<2 {
            var buf = [CChar](repeating: 0, count: Int(capacity))
            let n = llama_wrapper_format_chat(handle, roles, contents, messages.count, &buf, capacity)
            if n < 0 { break }
            if n < capacity {
                return String(decoding: buf[0..<Int(n)].map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            capacity = n + 1
        }
        // Fall back to hand-rolled ChatML (Qwen's template family).
        var prompt = ""
        for m in messages {
            prompt += "<|im_start|>\(m.role)\n\(m.content)<|im_end|>\n"
        }
        return prompt + "<|im_start|>assistant\n"
    }

    static func describeError(_ code: Int32) -> String {
        switch code {
        case -10: return "invalid arguments passed to the model (internal error)"
        case -11: return "the model context has no memory (internal error)"
        case -12, -14: return "couldn't tokenize the conversation"
        case -13: return "ran out of memory while preparing the prompt"
        case -15: return "the conversation is too long for this model's context"
        case -16: return "the model failed while reading the prompt (decode error)"
        case -17: return "the model failed while generating (decode error)"
        case -18: return "stopped"
        default: return "model error \(code)"
        }
    }
}
