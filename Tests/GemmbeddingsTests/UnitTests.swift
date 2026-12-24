import CoreML
import Foundation
import Testing
@testable import Gemmbeddings

private func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
    var little = value.littleEndian
    withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
}

private func makeSyntheticTokenizer(
    scalars: [(UInt32, Int32)],
    merges: [(left: Int32, right: Int32, rank: Int32, id: Int32)],
    vocabSize: Int = 64,
    bosId: Int32 = 2,
    eosId: Int32 = 1,
    padId: Int32 = 0,
    unkId: Int32 = 3,
    spaceId: Int32 = 4,
    maxTokenBytes: Int32 = 8
) throws -> GemmaTokenizer {
    let sortedScalars = scalars.sorted { $0.0 < $1.0 }
    var grouped = Array(repeating: [(right: Int32, rank: Int32, id: Int32)](), count: vocabSize)
    for merge in merges {
        grouped[Int(merge.left)].append((merge.right, merge.rank, merge.id))
    }
    for i in grouped.indices {
        grouped[i].sort { UInt32(bitPattern: $0.right) < UInt32(bitPattern: $1.right) }
    }
    var starts: [UInt32] = [0]
    var flatMerges: [(right: Int32, rank: Int32, id: Int32)] = []
    for list in grouped {
        flatMerges.append(contentsOf: list)
        starts.append(UInt32(flatMerges.count))
    }
    var data = Data("GTF2".utf8)
    for field: Int32 in [
        bosId, eosId, padId, unkId, spaceId, maxTokenBytes,
        Int32(sortedScalars.count), Int32(vocabSize), Int32(flatMerges.count),
    ] {
        appendLittleEndian(field, to: &data)
    }
    for byte in 0..<256 {
        appendLittleEndian(Int32(100 + byte), to: &data)
    }
    for (scalar, id) in sortedScalars {
        appendLittleEndian(scalar, to: &data)
        appendLittleEndian(id, to: &data)
    }
    for start in starts {
        appendLittleEndian(start, to: &data)
    }
    for entry in flatMerges {
        appendLittleEndian(UInt32(bitPattern: entry.right), to: &data)
        appendLittleEndian(entry.rank, to: &data)
        appendLittleEndian(entry.id, to: &data)
    }
    return try GemmaTokenizer(flat: data)
}

@Test func syntheticTokenizerMergesByRankAndFallsBackToBytes() throws {
    let tokenizer = try makeSyntheticTokenizer(
        scalars: [
            (UInt32(UnicodeScalar("a").value), 10),
            (UInt32(UnicodeScalar("b").value), 11),
            (UInt32(UnicodeScalar("c").value), 12),
        ],
        merges: [
            (left: 10, right: 11, rank: 2, id: 20),
            (left: 11, right: 12, rank: 1, id: 21),
            (left: 10, right: 21, rank: 3, id: 22),
        ]
    )
    #expect(tokenizer.tokenize("abc") == [22])
    #expect(tokenizer.tokenize("a b") == [10, 4, 11])
    #expect(tokenizer.tokenize("z") == [100 + Int32(Character("z").asciiValue!)])
    #expect(tokenizer.encode("abc ab", maxLength: 5) == [2, 22, 4, 20, 1])
    #expect(tokenizer.encode("abc ab", maxLength: 4) == [2, 22, 4, 1])

    #expect(throws: GemmbeddingsError.self) {
        _ = try GemmaTokenizer(flat: Data("BAD!".utf8))
    }
}

@Test func tokenTableDequantizesChannelsFirstAndClampsOutOfRangeIds() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-table-\(UUID().uuidString).q8")
    defer { try? FileManager.default.removeItem(at: url) }
    let rows = 3
    let hidden = TokenTable.hiddenSize
    var raw = Data(count: rows * (hidden + 2))
    raw.withUnsafeMutableBytes { buffer in
        let values = buffer.bindMemory(to: Int8.self)
        for c in 0..<hidden {
            values[0 * hidden + c] = 1
            values[1 * hidden + c] = -2
            values[2 * hidden + c] = Int8(c % 7)
        }
        let scalesOffset = rows * hidden
        let scales: [Float16] = [0.25, 0.5, 0.125]
        for (row, scale) in scales.enumerated() {
            var bits = scale.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { bytes in
                buffer.baseAddress!.advanced(by: scalesOffset + row * 2).copyMemory(from: bytes.baseAddress!, byteCount: 2)
            }
        }
    }
    try raw.write(to: url)

    let table = try TokenTable(url: url)
    #expect(table.rows == 3)
    let stride = 4
    let out = UnsafeMutablePointer<Float16>.allocate(capacity: hidden * stride)
    out.initialize(repeating: 0, count: hidden * stride)
    defer { out.deallocate() }

    table.writeChannelsFirst([-5, 1, 99], to: out, offset: 1, stride: stride)
    let root = Float(hidden).squareRoot()
    #expect(out[0 * stride + 1] == Float16(1 * 0.25 * root))
    #expect(out[0 * stride + 2] == Float16(-2 * 0.5 * root))
    #expect(out[5 * stride + 3] == Float16(5 * 0.125 * root))

    let filled = UnsafeMutablePointer<Float16>.allocate(capacity: hidden * stride)
    filled.initialize(repeating: 0, count: hidden * stride)
    defer { filled.deallocate() }
    table.fillChannelsFirst(1, count: 3, to: filled, offset: 1, stride: stride)
    for c in 0..<hidden {
        #expect(filled[c * stride + 0] == 0)
        for pos in 1...3 {
            #expect(filled[c * stride + pos] == out[c * stride + 2])
        }
    }

    let bad = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-bad-\(UUID().uuidString).q8")
    defer { try? FileManager.default.removeItem(at: bad) }
    try Data([1, 2, 3]).write(to: bad)
    #expect(throws: GemmbeddingsError.self) { _ = try TokenTable(url: bad) }
}

@Test func audioTruncationAndCachedLogMelWorkWithoutModelFiles() async throws {
    #expect(AudioFeatures.validFrames(samples: 0) == 0)
    #expect(AudioFeatures.validFrames(samples: 16_000) == 99)
    #expect(AudioFeatures.validFrames(samples: 480_000) == 2999)
    #expect(AudioFeatures.validFrames(samples: 640_000) == 3999)
    #expect(AudioFeatures.tokens(frames: 0) == 0)
    #expect(AudioFeatures.tokens(frames: 2999) == 750)
    #expect(AudioFeatures.tokens(frames: 3000) == 750)

    let fortySeconds = AudioInput.samples([Float](repeating: 0, count: 640_000), sampleRate: 16_000)
    #expect(fortySeconds.sampleCount() == 640_000)
    #expect(fortySeconds.exceeds(frames: Embedder.audioFrames))

    let twentySeconds = AudioInput.samples([Float](repeating: 0, count: 320_000), sampleRate: 16_000)
    #expect(twentySeconds.sampleCount() == 320_000)
    #expect(!twentySeconds.exceeds(frames: Embedder.audioFrames))

    let melURL = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-mel-\(UUID().uuidString).f32")
    defer { try? FileManager.default.removeItem(at: melURL) }
    var filterBytes = Data(count: MelFilters.bins * MelFilters.frequencies * 4)
    filterBytes.withUnsafeMutableBytes { raw in
        let floats = raw.bindMemory(to: Float.self)
        for i in 0..<floats.count { floats[i] = 0.01 }
    }
    try filterBytes.write(to: melURL)
    let filters = try MelFilters(url: melURL)
    let assets = AudioAssets(modelURL: melURL, frames: Embedder.audioFrames, filters: filters)

    #expect(throws: GemmbeddingsError.tooLong(limit: 750)) {
        _ = try Embedder.prepare(fortySeconds, truncation: .none, assets: assets)
    }
    let truncated = try Embedder.prepare(fortySeconds, truncation: .toInstalledSize, assets: assets)
    #expect(truncated.tokens == 750)

    let silence = [Float](repeating: 0, count: 16_000)
    let expectedFloor = logf(AudioFeatures.melFloor)
    let outputs = await withTaskGroup(of: ([Float], Int).self) { group in
        for _ in 0..<4 {
            group.addTask { AudioFeatures.logMel(silence, filters: filters) }
        }
        var results: [([Float], Int)] = []
        for await item in group { results.append(item) }
        return results
    }
    for (values, frames) in outputs {
        #expect(frames == 99)
        #expect(values.count == 99 * MelFilters.bins)
        #expect(values.allSatisfy { abs($0 - expectedFloor) < 1e-5 })
    }
}

@Test func inputsResetClearsPooledBuffers() throws {
    let inputs = try Inputs(S: 64, slots: 4)
    inputs.bias[0] = 0
    inputs.pool[0] = 1
    inputs.cosLocal[0] = 1
    inputs.sinLocal[0] = 1
    inputs.cosGlobal[0] = 1
    inputs.sinGlobal[0] = 1

    inputs.reset()
    #expect(inputs.bias[0] == -10_000)
    #expect(inputs.pool[0] == 0)
    #expect(inputs.cosLocal[0] == 0)
    #expect(inputs.sinLocal[0] == 0)
    #expect(inputs.cosGlobal[0] == 0)
    #expect(inputs.sinGlobal[0] == 0)
}

@Test func sequencePrefixDoesNotSplitSoftTokens() throws {
    let softArray = try MLMultiArray.contiguousFloat16(shape: [1, 10, 512])
    let soft = SoftTokens(array: softArray, count: 10, channelAxis: 2, tokenAxis: 1)
    let sequence = Sequence(pieces: [.tokens([2, 10, 11]), .soft(soft), .tokens([12, 1])])
    #expect(sequence.count == 15)
    #expect(sequence.prefix(15).count == 15)
    #expect(sequence.prefix(14).count == 14)
    #expect(sequence.prefix(10).count == 3)
    #expect(sequence.prefix(2).count == 2)
}

@Test func simdBicubicResizeMatchesScalarReference() {
    func scalarCubic(_ x: Double) -> Double {
        let a = -0.5
        let x = abs(x)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }
    func scalarResample(
        _ src: [UInt8], count: Int, lines: Int, lineStride: Int, step: Int, to newCount: Int, outLineStride: Int, outStep: Int
    ) -> [UInt8] {
        let scale = Double(count) / Double(newCount)
        let filterScale = max(scale, 1)
        let support = 2.0 * filterScale
        var starts = [Int](repeating: 0, count: newCount)
        var weights: [[Float]] = []
        for i in 0..<newCount {
            let center = (Double(i) + 0.5) * scale
            let low = max(Int(center - support + 0.5), 0)
            let high = min(Int(center + support + 0.5), count)
            var w = (low..<high).map { scalarCubic((Double($0) - center + 0.5) / filterScale) }
            let total = w.reduce(0, +)
            if total != 0 { w = w.map { $0 / total } }
            starts[i] = low
            weights.append(w.map(Float.init))
        }
        var out = [UInt8](repeating: 0, count: newCount * lines * 3)
        for line in 0..<lines {
            let base = line * lineStride
            let outBase = line * outLineStride
            for i in 0..<newCount {
                var r: Float = 0, g: Float = 0, b: Float = 0
                var at = base + starts[i] * step
                for w in weights[i] {
                    r += w * Float(src[at])
                    g += w * Float(src[at + 1])
                    b += w * Float(src[at + 2])
                    at += step
                }
                let o = outBase + i * outStep
                out[o] = UInt8(clamping: Int((r + 0.5).rounded(.down)))
                out[o + 1] = UInt8(clamping: Int((g + 0.5).rounded(.down)))
                out[o + 2] = UInt8(clamping: Int((b + 0.5).rounded(.down)))
            }
        }
        return out
    }

    let width = 73, height = 59
    var rgb = [UInt8](repeating: 0, count: width * height * 3)
    for y in 0..<height {
        for x in 0..<width {
            let i = (y * width + x) * 3
            rgb[i] = UInt8((x * 13 + y * 7) % 256)
            rgb[i + 1] = UInt8((x * 5 + y * 19 + 40) % 256)
            rgb[i + 2] = UInt8((x * 23 + y * 3 + 110) % 256)
        }
    }
    let image = RGBImage(width: width, height: height, rgb: Data(rgb))
    for (newW, newH) in [(48, 48), (96, 48), (32, 80)] {
        let fast = Array(image.resized(width: newW, height: newH).data)
        let hRef = scalarResample(rgb, count: width, lines: height, lineStride: width * 3, step: 3, to: newW, outLineStride: newW * 3, outStep: 3)
        let ref = scalarResample(hRef, count: height, lines: newW, lineStride: 3, step: newW * 3, to: newH, outLineStride: 3, outStep: newW * 3)
        #expect(fast == ref, "\(newW)x\(newH)")
    }
}

@Test func format2VisionSelectsPerBudgetModelsAndLoadIfInstalledReturnsNilWhenMissing() async throws {
    let textManifest = Manifest(
        format: 2,
        functions: [
            .init(name: "embed_64", tokens: 64, slots: 4),
            .init(name: "embed_288", tokens: 288, slots: 8),
            .init(name: "embed_512", tokens: 512, slots: 16),
            .init(name: "embed_1152", tokens: 1152, slots: 16),
        ],
        files: [], positionRows: nil, budgets: nil, frames: nil
    )
    let visionManifest = Manifest(
        format: 2,
        functions: ImageDetail.budgets.map { .init(name: "vision_\($0)", tokens: $0, slots: 1, patches: $0 * 9) },
        files: [], positionRows: 3360, budgets: ImageDetail.budgets, frames: nil
    )
    #expect(
        ModelStore.models(for: [.queries, .documentsUpTo(500), .imagesUpTo(.standard)], in: textManifest, vision: visionManifest)
            == ["embed_64", "embed_512", "vision_70", "vision_140", "vision_280"]
    )
    #expect(
        ModelStore.models(for: [.images], in: textManifest, vision: visionManifest)
            == ["embed_288", "embed_1152", "vision_70", "vision_140", "vision_280", "vision_560", "vision_1120"]
    )

    let empty = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-empty-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: empty) }
    #expect(try await Embedder.loadIfInstalled(for: [.queries], in: empty) == nil)
}
