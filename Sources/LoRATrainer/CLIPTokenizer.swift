#if TRAINER_MLX
import Foundation

// Build 9 — OpenAI CLIP BPE tokenizer, a faithful port of the
// vendored sd.cpp CLIPTokenizer (same merges data — extracted from
// the vendored clip_merges.hpp into ci/clip_merges.txt, staged into
// the .app at build time — same vocab construction, same split
// pattern, same normalize). Verified on the host against the known
// reference ids ("a photo of a cat" → 49406, 320, 1125, 539, 320,
// 2368, 49407).

enum TokenizerError: Error {
    case mergesMissing
    case mergesMalformed
}

final class CLIPTokenizer {
    private var encoder: [String: Int] = [:]
    private var ranks: [[String]: Int] = [:]  // key: [a, b]
    private var byteEncoder: [UInt8: String] = [:]
    private let splitRegex: NSRegularExpression

    init(mergesText: String) throws {
        splitRegex = try NSRegularExpression(
            pattern: "(?i:'s|'t|'re|'ve|'m|'ll|'d)|\\p{L}+|\\p{N}|[^\\s\\p{L}\\p{N}]+")
        // bytes_to_unicode: printable ranges keep their codepoint,
        // the rest map to 256+n in ascending order.
        var byteValues: [UInt8] = []
        var unicodeValues: [String] = []
        for b in 33 ... 126 { byteValues.append(UInt8(b)); unicodeValues.append(String(UnicodeScalar(UInt32(b))!)) }
        for b in 161 ... 172 { byteValues.append(UInt8(b)); unicodeValues.append(String(UnicodeScalar(UInt32(b))!)) }
        for b in 174 ... 255 { byteValues.append(UInt8(b)); unicodeValues.append(String(UnicodeScalar(UInt32(b))!)) }
        var n = 0
        for b in 0 ... 255 where !byteValues.contains(UInt8(b)) {
            byteValues.append(UInt8(b))
            unicodeValues.append(String(UnicodeScalar(256 + n)!))
            n += 1
        }
        for (b, u) in zip(byteValues, unicodeValues) { byteEncoder[b] = u }

        var lines = mergesText.components(separatedBy: "\n")
        guard let first = lines.first, first.hasPrefix("#version") else {
            throw TokenizerError.mergesMalformed
        }
        lines.removeFirst()
        let merges = lines.filter { !$0.isEmpty }
        guard merges.count == 48894 else { throw TokenizerError.mergesMalformed }
        var pairs: [[String]] = []
        for (i, line) in merges.enumerated() {
            let parts = line.components(separatedBy: " ")
            guard parts.count == 2 else { throw TokenizerError.mergesMalformed }
            pairs.append(parts)
            ranks[parts] = i
        }
        var vocab: [String] = unicodeValues
        vocab += unicodeValues.map { $0 + "</w>" }
        vocab += pairs.map { $0[0] + $0[1] }
        vocab += ["<|startoftext|>", "<|endoftext|>"]
        guard vocab.count == 49408 else { throw TokenizerError.mergesMalformed }
        for (i, tok) in vocab.enumerated() { encoder[tok] = i }
    }

    static func loadFromBundle() throws -> CLIPTokenizer {
        guard let url = Bundle.main.url(forResource: "clip_merges", withExtension: "txt"),
              let text = try? String(contentsOf: url, encoding: .utf8) else {
            throw TokenizerError.mergesMissing
        }
        return try CLIPTokenizer(mergesText: text)
    }

    private func bpe(_ token: String) -> [String] {
        var word = token.map { String($0) }
        guard !word.isEmpty else { return [] }
        word[word.count - 1] += "</w>"
        if word.count == 1 { return word }
        while true {
            var bestRank = Int.max
            var bestPair: [String]? = nil
            for i in 0 ..< (word.count - 1) {
                let pair = [word[i], word[i + 1]]
                if let r = ranks[pair], r < bestRank {
                    bestRank = r
                    bestPair = pair
                }
            }
            guard let pair = bestPair else { break }
            var newWord: [String] = []
            var i = 0
            while i < word.count {
                if i < word.count - 1, word[i] == pair[0], word[i + 1] == pair[1] {
                    newWord.append(word[i] + word[i + 1])
                    i += 2
                } else {
                    newWord.append(word[i])
                    i += 1
                }
            }
            word = newWord
            if word.count == 1 { break }
        }
        return word
    }

    /// 77 ids: BOS, tokens, EOS, EOS padding (CLIP's pad = EOS id).
    func tokenize(_ text: String) -> [Int32] {
        var normalized = text.replacingOccurrences(
            of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespaces)
            .lowercased()
        var ids: [Int32] = [49406]
        let ns = normalized as NSString
        let matches = splitRegex.matches(in: normalized, range: NSRange(location: 0, length: ns.length))
        for match in matches {
            let piece = ns.substring(with: match.range)
            let byteString = piece.utf8.map { byteEncoder[$0]! }.joined()
            for sub in bpe(byteString) {
                if let id = encoder[sub] { ids.append(Int32(id)) }
            }
        }
        ids.append(49407)
        if ids.count > 77 { ids = Array(ids.prefix(77)) }
        while ids.count < 77 { ids.append(49407) }
        return ids
    }
}
#endif
