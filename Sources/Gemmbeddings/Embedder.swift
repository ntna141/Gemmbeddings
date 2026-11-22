@preconcurrency import CoreML
import Foundation
import Synchronization

@available(iOS 18, macOS 15, *)
public final class Embedder: Sendable {
    static let nativeDimensions = 768
    static let maxInFlight = 4

    public let dimensions: Dimensions
    public let tokenizer: GemmaTokenizer
    public let functions: [Manifest.Function]
    public var maxTokens: Int { functions.last!.tokens }
    public let maxLoadedFunctions: Int

    private let table: TokenTable
    private let modelURL: URL
    private let computeUnits: MLComputeUnits
    private let rope: RopeTables
    private let state = Mutex(LoadedFunctions())

    private init(
        dimensions: Dimensions, tokenizer: GemmaTokenizer, functions: [Manifest.Function], table: TokenTable,
        modelURL: URL, computeUnits: MLComputeUnits, maxLoadedFunctions: Int
    ) {
        self.dimensions = dimensions
        self.tokenizer = tokenizer
        self.functions = functions
        self.table = table
        self.modelURL = modelURL
        self.computeUnits = computeUnits
        self.maxLoadedFunctions = maxLoadedFunctions
        rope = RopeTables(maxPosition: functions.last!.tokens)
    }

    public static func load(
        from directory: URL, dimensions: Dimensions = .d512, computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        maxLoadedFunctions: Int = 2
    ) async throws -> Embedder {
        try await ModelStore.prepare(directory: directory)
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let tokenizer = try GemmaTokenizer(
            tokenizerJsonURL: directory.appendingPathComponent(ModelStore.tokenizerFile))
        let table = try TokenTable(url: directory.appendingPathComponent(ModelStore.tableFile))
        return Embedder(
            dimensions: dimensions, tokenizer: tokenizer, functions: manifest.functions.sorted { $0.tokens < $1.tokens },
            table: table, modelURL: ModelStore.compiledURL(in: directory), computeUnits: computeUnits,
            maxLoadedFunctions: max(1, maxLoadedFunctions))
    }

    public func embed(query: String) async throws -> [Float] {
        try await embed(query, prompt: .searchQuery)
    }

    public func embed(document: String, title: String? = nil) async throws -> [Float] {
        try await embed(document, prompt: .document(title: title))
    }

    public func embed(_ text: String, prompt: Prompt) async throws -> [Float] {
        try await embed([(text, prompt)])[0]
    }

    public func embed(_ texts: [String], prompt: Prompt) async throws -> [[Float]] {
        try await embed(texts.map { ($0, prompt) })
    }

    public func embed(_ items: [(text: String, prompt: Prompt)]) async throws -> [[Float]] {
        let tokenized = items.map { tokenizer.encode($0.prompt.apply(to: $0.text), maxLength: maxTokens) }
        let jobs = Self.plan(tokenized.map(\.count), functions: functions)
        let vectors = try await withThrowingTaskGroup(of: [(Int, [Float])].self) { group in
            var result = [[Float]](repeating: [], count: items.count)
            var next = 0
            func addJob() {
                guard next < jobs.count else { return }
                let job = jobs[next]
                next += 1
                group.addTask {
                    let output = try await self.run(job.function, texts: job.indexes.map { tokenized[$0] })
                    return Array(zip(job.indexes, output))
                }
            }
            for _ in 0..<min(Self.maxInFlight, jobs.count) { addJob() }
            for try await pairs in group {
                for (index, vector) in pairs { result[index] = vector }
                addJob()
            }
            return result
        }
        return vectors.map(dimensions.truncate)
    }

    struct Job: Equatable {
        let function: Manifest.Function
        let indexes: [Int]
    }

    static func plan(_ counts: [Int], functions: [Manifest.Function]) -> [Job] {
        var jobs: [Job] = []
        for function in functions {
            let shorter = functions.last { $0.tokens < function.tokens }?.tokens ?? 0
            var open: [(indexes: [Int], used: Int)] = []
            for (index, count) in counts.enumerated()
            where count > shorter && (count <= function.tokens || function == functions.last) {
                let count = min(count, function.tokens)
                if let slot = open.firstIndex(where: { $0.used + count <= function.tokens && $0.indexes.count < function.slots }) {
                    open[slot].indexes.append(index)
                    open[slot].used += count
                } else {
                    open.append(([index], count))
                }
            }
            jobs += open.map { Job(function: function, indexes: $0.indexes) }
        }
        return jobs
    }

    public func prewarm(_ names: [String]? = nil) async throws {
        for function in functions where (names ?? [functions[0].name]).contains(function.name) {
            _ = try await model(function.name)
        }
    }

    public func unload() {
        state.withLock { $0.tasks.removeAll() }
    }

    public var loadedFunctions: [String] {
        state.withLock { $0.tasks.keys.sorted() }
    }

    private func model(_ name: String) async throws -> MLModel {
        let task = state.withLock { state in
            state.clock += 1
            state.lastUse[name] = state.clock
            if let existing = state.tasks[name] { return existing }
            while state.tasks.count >= maxLoadedFunctions,
                  let oldest = state.tasks.keys.min(by: { state.lastUse[$0, default: 0] < state.lastUse[$1, default: 0] }) {
                state.tasks[oldest] = nil
            }
            let modelURL = modelURL
            let computeUnits = computeUnits
            let task = Task {
                let configuration = MLModelConfiguration()
                configuration.computeUnits = computeUnits
                configuration.functionName = name
                return LoadedModel(model: try await MLModel.load(contentsOf: modelURL, configuration: configuration))
            }
            state.tasks[name] = task
            return task
        }
        do {
            return try await task.value.model
        } catch {
            state.withLock { state in
                if state.tasks[name] == task { state.tasks[name] = nil }
            }
            throw error
        }
    }

    private func run(_ function: Manifest.Function, texts: [[Int32]]) async throws -> [[Float]] {
        let S = function.tokens
        let texts = texts.map { Array($0.prefix(S)) }
        let model = try await model(function.name)
        let inputs = try Inputs(S: S, slots: function.slots)
        var offset = 0
        var segments: [(offset: Int, count: Int)] = []
        for (slot, ids) in texts.enumerated() {
            table.writeChannelsFirst(ids, to: inputs.embeds, offset: offset, stride: S)
            (inputs.pool + slot * S + offset).update(repeating: Float16(1 / Float(ids.count)), count: ids.count)
            for key in offset..<(offset + ids.count) {
                (inputs.bias + key * S + offset).update(repeating: 0, count: ids.count)
            }
            segments.append((offset, ids.count))
            offset += ids.count
        }
        for position in offset..<S { inputs.bias[position * S + position] = 0 }
        table.writeChannelsFirst(
            [Int32](repeating: tokenizer.padId, count: S - offset), to: inputs.embeds, offset: offset, stride: S)
        rope.write(segments, into: inputs)
        let output = try await model.prediction(from: inputs.provider)
        guard let embedding = output.featureValue(for: "embedding")?.multiArrayValue,
              embedding.count == Self.nativeDimensions * function.slots
        else { throw GemmbeddingsError.predictionFailed("\(function.name) returned no [768, \(function.slots)] embedding") }
        return Self.columns(of: embedding, count: texts.count)
    }

    private static func columns(of array: MLMultiArray, count: Int) -> [[Float]] {
        let channelStride = array.strides[1].intValue
        let slotStride = array.strides[3].intValue
        return (0..<count).map { slot in
            (0..<nativeDimensions).map { channel in
                let index = channel * channelStride + slot * slotStride
                return array.dataType == .float16
                    ? Float(array.dataPointer.assumingMemoryBound(to: Float16.self)[index])
                    : array.dataPointer.assumingMemoryBound(to: Float.self)[index]
            }
        }
    }
}

@available(iOS 18, macOS 15, *)
struct Inputs {
    let S: Int
    let arrays: [String: MLMultiArray]
    let embeds, bias, cosLocal, sinLocal, cosGlobal, sinGlobal, pool: UnsafeMutablePointer<Float16>

    init(S: Int, slots: Int) throws {
        self.S = S
        func array(_ shape: [Int]) throws -> MLMultiArray {
            let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
            memset(a.dataPointer, 0, a.count * 2)
            return a
        }
        let arrays = [
            "embeds": try array([1, TokenTable.hiddenSize, 1, S]),
            "bias": try array([1, 1, S, S]),
            "cos_l": try array([1, 1, 256, S]), "sin_l": try array([1, 1, 256, S]),
            "cos_g": try array([1, 1, 512, S]), "sin_g": try array([1, 1, 512, S]),
            "pool": try array([1, 1, slots, S]),
        ]
        self.arrays = arrays
        func pointer(_ name: String) -> UnsafeMutablePointer<Float16> {
            arrays[name]!.dataPointer.assumingMemoryBound(to: Float16.self)
        }
        embeds = pointer("embeds")
        bias = pointer("bias")
        cosLocal = pointer("cos_l")
        sinLocal = pointer("sin_l")
        cosGlobal = pointer("cos_g")
        sinGlobal = pointer("sin_g")
        pool = pointer("pool")
        bias.update(repeating: -10_000, count: S * S)
    }

    var provider: MLDictionaryFeatureProvider {
        get throws { try MLDictionaryFeatureProvider(dictionary: arrays.mapValues { MLFeatureValue(multiArray: $0) }) }
    }
}

struct RopeTables: Sendable {
    private let cosLocal, sinLocal, negSinLocal, cosGlobal, sinGlobal, negSinGlobal: [Float16]
    private let maxPosition: Int

    init(maxPosition: Int) {
        self.maxPosition = maxPosition
        func tables(dimension: Int, theta: Double) -> ([Float16], [Float16], [Float16]) {
            let half = dimension / 2
            var cos = [Float16](repeating: 0, count: half * maxPosition)
            var sin = cos
            for i in 0..<half {
                let inverse = 1 / pow(theta, Double(2 * i) / Double(dimension))
                for position in 0..<maxPosition {
                    let angle = Double(position) * inverse
                    cos[i * maxPosition + position] = Float16(Foundation.cos(angle))
                    sin[i * maxPosition + position] = Float16(Foundation.sin(angle))
                }
            }
            return (cos, sin, sin.map { -$0 })
        }
        (cosLocal, sinLocal, negSinLocal) = tables(dimension: 256, theta: 10_000)
        (cosGlobal, sinGlobal, negSinGlobal) = tables(dimension: 512, theta: 1_000_000)
    }

    @available(iOS 18, macOS 15, *)
    func write(_ segments: [(offset: Int, count: Int)], into inputs: Inputs) {
        let S = inputs.S
        func fill(_ cos: [Float16], _ sin: [Float16], _ negSin: [Float16], half: Int,
                  cosOut: UnsafeMutablePointer<Float16>, sinOut: UnsafeMutablePointer<Float16>) {
            cos.withUnsafeBufferPointer { cos in
                sin.withUnsafeBufferPointer { sin in
                    negSin.withUnsafeBufferPointer { negSin in
                        for i in 0..<half {
                            let source = i * maxPosition
                            for (offset, count) in segments {
                                (cosOut + i * S + offset).update(from: cos.baseAddress! + source, count: count)
                                (cosOut + (i + half) * S + offset).update(from: cos.baseAddress! + source, count: count)
                                (sinOut + i * S + offset).update(from: negSin.baseAddress! + source, count: count)
                                (sinOut + (i + half) * S + offset).update(from: sin.baseAddress! + source, count: count)
                            }
                        }
                    }
                }
            }
        }
        fill(cosLocal, sinLocal, negSinLocal, half: 128, cosOut: inputs.cosLocal, sinOut: inputs.sinLocal)
        fill(cosGlobal, sinGlobal, negSinGlobal, half: 256, cosOut: inputs.cosGlobal, sinOut: inputs.sinGlobal)
    }
}

@available(iOS 18, macOS 15, *)
private struct LoadedFunctions {
    var tasks: [String: Task<LoadedModel, any Error>] = [:]
    var lastUse: [String: Int] = [:]
    var clock = 0
}

struct LoadedModel: @unchecked Sendable {
    let model: MLModel
}
