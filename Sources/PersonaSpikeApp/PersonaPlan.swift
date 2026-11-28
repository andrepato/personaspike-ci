import Foundation

/// The structured plan the text model must produce. Strict shape,
/// tolerant extraction (see PersonaPlanParser).
struct PersonaPlan: Codable, Equatable, Sendable {
    struct Appearance: Codable, Equatable, Sendable {
        var face: String
        var hair: String
        var body: String
        var signatureLook: String
    }
    struct ImageSpec: Codable, Equatable, Sendable {
        var kind: String        // portrait | fullbody | scene1 | scene2
        var prompt: String
    }
    var name: String
    var age: Int
    var appearance: Appearance
    var personality: String
    var backstory: String
    var styleNotes: String
    var negativePrompt: String
    var images: [ImageSpec]

    /// Human-readable diff lines between two plans (for iteration).
    static func diff(from old: PersonaPlan, to new: PersonaPlan) -> [String] {
        var lines: [String] = []
        func cmp(_ label: String, _ a: String, _ b: String) {
            if a != b { lines.append("\(label): \"\(a)\" → \"\(b)\"") }
        }
        cmp("name", old.name, new.name)
        if old.age != new.age { lines.append("age: \(old.age) → \(new.age)") }
        cmp("face", old.appearance.face, new.appearance.face)
        cmp("hair", old.appearance.hair, new.appearance.hair)
        cmp("body", old.appearance.body, new.appearance.body)
        cmp("signature look", old.appearance.signatureLook, new.appearance.signatureLook)
        cmp("personality", old.personality, new.personality)
        cmp("backstory", old.backstory, new.backstory)
        cmp("style notes", old.styleNotes, new.styleNotes)
        cmp("negative prompt", old.negativePrompt, new.negativePrompt)
        let oldPrompts = Dictionary(uniqueKeysWithValues: old.images.map { ($0.kind, $0.prompt) })
        for image in new.images where oldPrompts[image.kind] != image.prompt {
            lines.append("image \(image.kind): prompt changed")
        }
        return lines
    }

    /// Image kinds whose prompt differs from the previous plan —
    /// exactly the set an iteration regenerates.
    static func affectedKinds(from old: PersonaPlan, to new: PersonaPlan) -> [String] {
        let oldPrompts = Dictionary(uniqueKeysWithValues: old.images.map { ($0.kind, $0.prompt) })
        return new.images.filter { oldPrompts[$0.kind] != $0.prompt }.map { $0.kind }
    }
}

/// Tolerant JSON extraction, AgentSpike-style: find the first
/// balanced {...} block (string-aware), try strict decode, then a
/// light cleanup pass (trailing commas) and decode again.
enum PersonaPlanParser {
    static func parse(_ text: String) -> PersonaPlan? {
        guard let json = extractJSONObject(text) else { return nil }
        let decoder = JSONDecoder()
        if let plan = try? decoder.decode(PersonaPlan.self, from: Data(json.utf8)) {
            return sanitized(plan)
        }
        let cleaned = json.replacingOccurrences(of: ",\\s*([}\\]])", with: "$1",
                                                options: .regularExpression)
        if let plan = try? decoder.decode(PersonaPlan.self, from: Data(cleaned.utf8)) {
            return sanitized(plan)
        }
        return nil
    }

    /// Validation per the brief: adult age, all fields present and
    /// non-empty, at least the 4 required images. Returns a repaired
    /// plan or nil.
    static func sanitized(_ plan: PersonaPlan) -> PersonaPlan? {
        var p = plan
        guard p.age >= 18, p.age <= 99 else { return nil }
        guard !p.name.trimmingCharacters(in: .whitespaces).isEmpty,
              !p.appearance.face.isEmpty, !p.appearance.hair.isEmpty,
              !p.appearance.body.isEmpty, !p.appearance.signatureLook.isEmpty,
              !p.personality.isEmpty, !p.backstory.isEmpty else { return nil }
        if p.negativePrompt.isEmpty {
            p.negativePrompt = "blurry, deformed, extra fingers, bad anatomy, watermark, text"
        }
        let required = ["portrait", "fullbody", "scene1", "scene2"]
        var byKind: [String: PersonaPlan.ImageSpec] = [:]
        for image in p.images { byKind[image.kind] = image }
        for kind in required where byKind[kind] == nil || byKind[kind]!.prompt.isEmpty {
            return nil
        }
        p.images = required.map { byKind[$0]! }
        return p
    }

    static func extractJSONObject(_ text: String) -> String? {
        guard let start = text.firstIndex(of: "{") else { return nil }
        var depth = 0
        var inString = false
        var escaped = false
        var index = start
        while index < text.endIndex {
            let ch = text[index]
            if inString {
                if escaped { escaped = false }
                else if ch == "\\" { escaped = true }
                else if ch == "\"" { inString = false }
            } else {
                switch ch {
                case "\"": inString = true
                case "{": depth += 1
                case "}":
                    depth -= 1
                    if depth == 0 {
                        return String(text[start...index])
                    }
                default: break
                }
            }
            index = text.index(after: index)
        }
        return nil
    }
}

/// The system prompt that makes the orchestration work: one JSON
/// object, nothing else, with the persona's look repeated verbatim
/// in every image prompt (that's what buys cross-image consistency
/// from a text-to-image model with no face-ID).
enum PersonaPrompts {
    static let system = """
        You are the persona-design engine inside an on-device photo app. \
        You answer with ONE JSON object and nothing else — no markdown, \
        no commentary. The JSON must match this shape exactly:
        {"name": String, "age": Int (18-99, an adult), \
        "appearance": {"face": String, "hair": String, "body": String, "signatureLook": String}, \
        "personality": String, "backstory": String (2-3 sentences), "styleNotes": String, \
        "negativePrompt": String, \
        "images": [{"kind": "portrait", "prompt": String}, {"kind": "fullbody", "prompt": String}, \
        {"kind": "scene1", "prompt": String}, {"kind": "scene2", "prompt": String}]}
        Rules: every image prompt is a photorealistic photo prompt for a text-to-image model. \
        Repeat the SAME face, hair, body and signature-look description verbatim in all four \
        prompts so the same person appears in every photo. Portrait = head-and-shoulders close-up. \
        Fullbody = full-length shot. scene1/scene2 = two different everyday scenes or outfits \
        that fit the backstory. Start each image prompt with "photorealistic photo of".
        """

    static func createUser(instruction: String) -> String {
        "Create a persona from this instruction: \"\(instruction)\""
    }

    static func reviseUser(plan: PersonaPlan, change: String) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let current = (try? encoder.encode(plan)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return """
            Here is the current persona plan JSON:
            \(current)
            Apply this change: "\(change)". Return the FULL revised plan as one JSON object \
            in the same shape. Change only what the request implies; keep everything else \
            identical, and keep the repeated look description consistent across all four \
            image prompts (update every prompt that mentions a changed trait).
            """
    }
}
