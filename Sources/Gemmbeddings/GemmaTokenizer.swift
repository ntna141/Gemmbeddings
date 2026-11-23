// Adapted from FluidInference/FluidUse (EmbeddingGemma2Tokenizer.swift, commit b51f7ad),
// licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
import Foundation

final class GemmaTokenizer: Sendable {
    let bosId: Int32
    let eosId: Int32
    let padId: Int32
    let maxTokenBytes: Int

    private let vocab: [[UInt8]: Int32]
    private let merges: [UInt64: (rank: Int32, id: Int32)]
    private let byteIds: [Int32]
    private let unkId: Int32

    convenience init(url: URL) throws {
        guard let data = try? Data(contentsOf: url) else {
            throw GemmbeddingsError.invalidAsset("missing \(url.lastPathComponent)")
        }
        try self.init(compressed: data)
    }

    init(compressed: Data) throws {
        guard let payload = try? (compressed as NSData).decompressed(using: .zlib) as Data,
              let (tokens, pairs) = Self.read(payload)
        else { throw GemmbeddingsError.invalidAsset("tokenizer.bin is not a Gemma BPE tokenizer") }
        var vocab: [[UInt8]: Int32] = [:]
        vocab.reserveCapacity(tokens.count)
        for (id, token) in tokens.enumerated() { vocab[token] = Int32(id) }
        func id(_ token: String) -> Int32? { vocab[Array(token.utf8)] }
        guard let bos = id("<bos>"), let eos = id("<eos>"), let pad = id("<pad>") else {
            throw GemmbeddingsError.invalidAsset("tokenizer.bin has no <bos>, <eos> or <pad>")
        }
        var merges: [UInt64: (rank: Int32, id: Int32)] = [:]
        merges.reserveCapacity(pairs.count)
        for (rank, pair) in pairs.enumerated() {
            guard let merged = vocab[tokens[Int(pair.0)] + tokens[Int(pair.1)]] else { continue }
            merges[Self.key(pair.0, pair.1)] = (Int32(rank), merged)
        }
        self.vocab = vocab
        maxTokenBytes = max(tokens.map(\.count).max() ?? 1, 4)
        self.merges = merges
        unkId = id("<unk>") ?? 3
        byteIds = (0..<256).map { id(String(format: "<0x%02X>", $0)) ?? id("<unk>") ?? 3 }
        bosId = bos
        eosId = eos
        padId = pad
    }

    private static func read(_ data: Data) -> (tokens: [[UInt8]], pairs: [(Int32, Int32)])? {
        data.withUnsafeBytes { raw -> (tokens: [[UInt8]], pairs: [(Int32, Int32)])? in
            func u32(_ offset: Int) -> Int { Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self))) }
            guard raw.count >= 12, raw.prefix(4).elementsEqual("GTB1".utf8) else { return nil }
            let vocabCount = u32(4), mergeCount = u32(8)
            guard vocabCount > 0, vocabCount < Int(Int32.max), raw.count >= 12 + vocabCount else { return nil }
            let lengths = raw[12..<(12 + vocabCount)]
            var offset = 12 + vocabCount
            let bytesEnd = offset + lengths.reduce(0) { $0 + Int($1) }
            guard raw.count == bytesEnd + mergeCount * 8 else { return nil }
            var tokens: [[UInt8]] = []
            tokens.reserveCapacity(vocabCount)
            for length in lengths {
                tokens.append(Array(raw[offset..<(offset + Int(length))]))
                offset += Int(length)
            }
            var pairs: [(Int32, Int32)] = []
            pairs.reserveCapacity(mergeCount)
            for index in 0..<mergeCount {
                let left = u32(bytesEnd + index * 8), right = u32(bytesEnd + index * 8 + 4)
                guard left < vocabCount, right < vocabCount else { return nil }
                pairs.append((Int32(left), Int32(right)))
            }
            return (tokens, pairs)
        }
    }

    func encode(_ text: String, maxLength: Int) -> [Int32] {
        [bosId] + tokenize(text, limit: maxLength).prefix(max(maxLength - 2, 0)) + [eosId]
    }

    func tokenize(_ text: String, limit: Int) -> [Int32] {
        let (padded, overflowed) = limit.addingReportingOverflow(32)
        let (bound, tooLarge) = padded.multipliedReportingOverflow(by: maxTokenBytes)
        guard !overflowed, !tooLarge, text.utf8.count > bound else { return tokenize(text) }
        return tokenize(String(decoding: text.utf8.prefix(bound), as: UTF8.self))
    }

    func tokenize(_ text: String) -> [Int32] {
        let space = vocab[Array("\u{2581}".utf8)] ?? unkId
        var ids: [Int32] = []
        for scalar in text.unicodeScalars {
            if scalar == " " {
                ids.append(space)
                continue
            }
            let bytes = Array(String(scalar).utf8)
            if let id = vocab[bytes] {
                ids.append(id)
            } else {
                for byte in bytes { ids.append(byteIds[Int(byte)]) }
            }
        }
        return merge(ids)
    }

    private func merge(_ initial: [Int32]) -> [Int32] {
        let count = initial.count
        guard count > 1 else { return initial }
        var ids = initial
        var next = Array(1...count)
        var previous = Array(-1..<(count - 1))
        var alive = [Bool](repeating: true, count: count)
        var heap = MergeHeap()
        for index in 0..<(count - 1) {
            if let merge = merges[Self.key(ids[index], ids[index + 1])] {
                heap.push(.init(rank: merge.rank, position: Int32(index), left: ids[index], right: ids[index + 1]))
            }
        }
        while let candidate = heap.pop() {
            let position = Int(candidate.position)
            let right = next[position]
            guard alive[position], right < count, ids[position] == candidate.left, ids[right] == candidate.right,
                let merge = merges[Self.key(candidate.left, candidate.right)]
            else { continue }
            ids[position] = merge.id
            alive[right] = false
            next[position] = next[right]
            if next[right] < count { previous[next[right]] = position }
            let before = previous[position]
            if before >= 0, let pair = merges[Self.key(ids[before], ids[position])] {
                heap.push(.init(rank: pair.rank, position: Int32(before), left: ids[before], right: ids[position]))
            }
            let after = next[position]
            if after < count, let pair = merges[Self.key(ids[position], ids[after])] {
                heap.push(.init(rank: pair.rank, position: Int32(position), left: ids[position], right: ids[after]))
            }
        }
        var result: [Int32] = []
        result.reserveCapacity(count)
        var index = 0
        while index < count {
            result.append(ids[index])
            index = next[index]
        }
        return result
    }

    private static func key(_ left: Int32, _ right: Int32) -> UInt64 {
        UInt64(UInt32(bitPattern: left)) << 32 | UInt64(UInt32(bitPattern: right))
    }
}

private struct MergeHeap {
    struct Entry {
        let rank: Int32
        let position: Int32
        let left: Int32
        let right: Int32

        func precedes(_ other: Entry) -> Bool {
            rank != other.rank ? rank < other.rank : position < other.position
        }
    }

    private var entries: [Entry] = []

    mutating func push(_ entry: Entry) {
        entries.append(entry)
        var child = entries.count - 1
        while child > 0 {
            let parent = (child - 1) / 2
            guard entries[child].precedes(entries[parent]) else { break }
            entries.swapAt(child, parent)
            child = parent
        }
    }

    mutating func pop() -> Entry? {
        guard let first = entries.first else { return nil }
        let last = entries.removeLast()
        if !entries.isEmpty {
            entries[0] = last
            var parent = 0
            while true {
                let left = 2 * parent + 1
                let right = left + 1
                var best = parent
                if left < entries.count, entries[left].precedes(entries[best]) { best = left }
                if right < entries.count, entries[right].precedes(entries[best]) { best = right }
                guard best != parent else { break }
                entries.swapAt(parent, best)
                parent = best
            }
        }
        return first
    }
}
