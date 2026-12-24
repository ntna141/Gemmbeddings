// Adapted from FluidInference/FluidUse (EmbeddingGemma2Tokenizer.swift, commit b51f7ad),
// licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
import Foundation

final class GemmaTokenizer: Sendable {
    let bosId: Int32
    let eosId: Int32
    let padId: Int32
    let maxTokenBytes: Int

    private let flat: Data
    private let unkId: Int32
    private let spaceId: Int32
    private let byteIds: [Int32]
    private let asciiIds: [Int32]
    private let scalarCount: Int
    private let scalars: Int
    private let starts: Int
    private let merges: Int

    private static let header = 4 + 9 * 4 + 256 * 4

    convenience init(url: URL) throws {
        guard let flat = try? Data(contentsOf: url, options: .alwaysMapped) else {
            throw GemmbeddingsError.invalidAsset("missing \(url.lastPathComponent)")
        }
        try self.init(flat: flat)
    }

    init(flat: Data) throws {
        var fields: [Int32] = []
        var bytes: [Int32] = []
        let complete = flat.withUnsafeBytes { raw -> Bool in
            guard raw.count >= Self.header, raw.prefix(4).elementsEqual("GTF2".utf8) else { return false }
            func i32(_ offset: Int) -> Int32 { Int32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: Int32.self)) }
            fields = (0..<9).map { i32(4 + $0 * 4) }
            bytes = (0..<256).map { i32(40 + $0 * 4) }
            guard fields.allSatisfy({ $0 >= 0 }) else { return false }
            return raw.count == Self.header + Int(fields[6]) * 8 + (Int(fields[7]) + 1) * 4 + Int(fields[8]) * 12
        }
        guard complete else { throw GemmbeddingsError.invalidAsset("the tokenizer file is not a Gemma tokenizer table") }
        self.flat = flat
        bosId = fields[0]
        eosId = fields[1]
        padId = fields[2]
        unkId = fields[3]
        spaceId = fields[4]
        maxTokenBytes = Int(fields[5])
        scalarCount = Int(fields[6])
        byteIds = bytes
        scalars = Self.header
        starts = scalars + scalarCount * 8
        merges = starts + (Int(fields[7]) + 1) * 4
        let count = Int(fields[6])
        var ascii = [Int32](repeating: -1, count: 128)
        flat.withUnsafeBytes { raw in
            for i in 0..<count {
                let value = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: Self.header + i * 8, as: UInt32.self))
                if value >= 128 { break }
                ascii[Int(value)] = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: Self.header + i * 8 + 4, as: Int32.self))
            }
        }
        ascii[32] = fields[4]
        asciiIds = ascii
    }

    private func id(of scalar: Unicode.Scalar, in raw: UnsafeRawBufferPointer) -> Int32? {
        var low = 0
        var high = scalarCount
        while low < high {
            let middle = (low + high) / 2
            let found = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: scalars + middle * 8, as: UInt32.self))
            if found == scalar.value {
                return Int32(littleEndian: raw.loadUnaligned(fromByteOffset: scalars + middle * 8 + 4, as: Int32.self))
            }
            if found < scalar.value { low = middle + 1 } else { high = middle }
        }
        return nil
    }

    private func rule(_ left: Int32, _ right: Int32, in raw: UnsafeRawBufferPointer) -> (rank: Int32, id: Int32)? {
        var low = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: starts + Int(left) * 4, as: UInt32.self)))
        var high = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: starts + Int(left) * 4 + 4, as: UInt32.self)))
        let wanted = UInt32(bitPattern: right)
        while low < high {
            let middle = (low + high) / 2
            let entry = merges + middle * 12
            let found = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: entry, as: UInt32.self))
            if found == wanted {
                return (
                    Int32(littleEndian: raw.loadUnaligned(fromByteOffset: entry + 4, as: Int32.self)),
                    Int32(littleEndian: raw.loadUnaligned(fromByteOffset: entry + 8, as: Int32.self))
                )
            }
            if found < wanted { low = middle + 1 } else { high = middle }
        }
        return nil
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
        flat.withUnsafeBytes { raw in
            var ids: [Int32] = []
            ids.reserveCapacity(text.utf8.count)
            for scalar in text.unicodeScalars {
                let value = scalar.value
                if value < 128 {
                    let id = asciiIds[Int(value)]
                    if id >= 0 {
                        ids.append(id)
                    } else {
                        ids.append(byteIds[Int(value)])
                    }
                } else if let id = id(of: scalar, in: raw) {
                    ids.append(id)
                } else {
                    for byte in String(scalar).utf8 { ids.append(byteIds[Int(byte)]) }
                }
            }
            return merge(ids, in: raw)
        }
    }

    private func merge(_ initial: [Int32], in raw: UnsafeRawBufferPointer) -> [Int32] {
        let count = initial.count
        guard count > 1 else { return initial }
        var ids = initial
        var next = Array(1...count)
        var previous = Array(-1..<(count - 1))
        var alive = [Bool](repeating: true, count: count)
        var heap = MergeHeap()
        for index in 0..<(count - 1) {
            if let merge = rule(ids[index], ids[index + 1], in: raw) {
                heap.push(.init(rank: merge.rank, position: Int32(index), left: ids[index], right: ids[index + 1], merged: merge.id))
            }
        }
        while let candidate = heap.pop() {
            let position = Int(candidate.position)
            let right = next[position]
            guard alive[position], right < count, ids[position] == candidate.left, ids[right] == candidate.right
            else { continue }
            ids[position] = candidate.merged
            alive[right] = false
            next[position] = next[right]
            if next[right] < count { previous[next[right]] = position }
            let before = previous[position]
            if before >= 0, let pair = rule(ids[before], ids[position], in: raw) {
                heap.push(.init(rank: pair.rank, position: Int32(before), left: ids[before], right: ids[position], merged: pair.id))
            }
            let after = next[position]
            if after < count, let pair = rule(ids[position], ids[after], in: raw) {
                heap.push(.init(rank: pair.rank, position: Int32(position), left: ids[position], right: ids[after], merged: pair.id))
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

}

private struct MergeHeap {
    struct Entry {
        let rank: Int32
        let position: Int32
        let left: Int32
        let right: Int32
        let merged: Int32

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
