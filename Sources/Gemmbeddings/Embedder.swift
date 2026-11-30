@preconcurrency import CoreML
import Foundation

public actor Embedder {
    static let nativeDimensions = 768

    public nonisolated let dimensions: Dimensions
    nonisolated let tokenizer: GemmaTokenizer
    nonisolated let functions: [Manifest.Function]
    public nonisolated var maxTokens: Int { functions.last!.tokens }

    nonisolated let table: TokenTable
    nonisolated let directory: URL
    nonisolated let computeUnits: MLComputeUnits
    nonisolated let visionComputeUnits: MLComputeUnits
    nonisolated let audioComputeUnits: MLComputeUnits
    nonisolated let rope: RopeTables
    nonisolated let maxPreparationMemory: Int
    nonisolated let idleUnload: Duration?

    private var tasks: [String: Task<LoadedModel, any Error>] = [:]
    private var idleTimer: Task<Void, Never>?
    private nonisolated let pressure: MemoryPressure?
    var vision: VisionAssets?
    var audio: AudioAssets?

    private init(
        dimensions: Dimensions, tokenizer: GemmaTokenizer, functions: [Manifest.Function], table: TokenTable,
        directory: URL, computeUnits: MLComputeUnits, visionComputeUnits: MLComputeUnits,
        audioComputeUnits: MLComputeUnits, maxPreparationMemory: Int, idleUnload: Duration?,
        unloadOnMemoryPressure: Bool
    ) {
        self.dimensions = dimensions
        self.tokenizer = tokenizer
        self.functions = functions
        self.table = table
        self.directory = directory
        self.computeUnits = computeUnits
        self.visionComputeUnits = visionComputeUnits
        self.audioComputeUnits = audioComputeUnits
        self.maxPreparationMemory = maxPreparationMemory
        self.idleUnload = idleUnload
        rope = RopeTables(maxPosition: functions.last!.tokens)
        let watcher = unloadOnMemoryPressure ? MemoryPressure() : nil
        pressure = watcher
        if let watcher {
            watcher.start { [weak self] in
                Task { await self?.unload() }
            }
        }
    }

    deinit {
        idleTimer?.cancel()
    }

    @concurrent public static func load(
        from directory: URL, dimensions: Dimensions = .d512, computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        visionComputeUnits: MLComputeUnits = .cpuAndGPU, audioComputeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        maxPreparationMemory: Int = 512 << 20, idleUnload: Duration? = nil, unloadOnMemoryPressure: Bool = true
    ) async throws -> Embedder {
        try await ModelStore.prepare(.text, directory: directory)
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let tokenizer = try GemmaTokenizer(url: directory.appendingPathComponent(ModelStore.tokenizerFile))
        let table = try TokenTable(url: directory.appendingPathComponent(ModelStore.tableFile))
        return Embedder(
            dimensions: dimensions, tokenizer: tokenizer, functions: manifest.functions.sorted { $0.tokens < $1.tokens },
            table: table, directory: directory, computeUnits: computeUnits, visionComputeUnits: visionComputeUnits,
            audioComputeUnits: audioComputeUnits, maxPreparationMemory: maxPreparationMemory, idleUnload: idleUnload,
            unloadOnMemoryPressure: unloadOnMemoryPressure)
    }

    @concurrent public func embed(_ input: Input) async throws -> [Float] {
        try await single(Item(input))
    }

    public nonisolated func embeddings(_ inputs: [Input]) -> Embeddings {
        embeddings(items: inputs.map(Item.init))
    }

    @concurrent public func tokenCount(of input: Input) async throws -> Int {
        try tokens(in: Item(input))
    }

    @concurrent public func willTruncate(_ input: Input) async throws -> Bool {
        let limit = try limit(for: input.truncation, available: installedFunctions)
        return try tokens(in: Item(input), upTo: limit + 1) > limit
    }

    @concurrent public func pageCount(ofPDFAt url: URL) async throws -> Int {
        try ImageSource.pageCount(at: url)
    }

    public nonisolated var functionNames: [String] { functions.map(\.name) }

    public var largestLoadedSize: Int? { try? largestAvailable(Set(loadedFunctions)) }

    nonisolated var installedFunctions: Set<String> {
        Set(functions.map(\.name).filter {
            FileManager.default.fileExists(atPath: ModelStore.compiledURL(size: $0, in: directory).path)
        })
    }

    struct Job: Equatable {
        let function: Manifest.Function
        let indexes: [Int]
    }

    static func plan(_ counts: [Int], functions all: [Manifest.Function], available: Set<String>) throws -> [Job] {
        let functions = all.filter { available.contains($0.name) }
        for count in counts {
            let needed = all.first { count <= $0.tokens } ?? all.last!
            guard functions.contains(where: { $0.tokens >= needed.tokens }) else {
                throw GemmbeddingsError.notInstalled(needed.name)
            }
        }
        return plan(counts, functions: functions)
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

    @concurrent public func load(_ names: [String]? = nil) async throws {
        let functions = try selected(names)
        try await withThrowingTaskGroup(of: Void.self) { group in
            for function in functions {
                group.addTask { _ = try await self.model(function.name) }
            }
            try await group.waitForAll()
        }
    }

    public func unload(_ names: [String]? = nil) {
        let released: [Task<LoadedModel, any Error>]
        if let names {
            released = names.compactMap { tasks.removeValue(forKey: $0) }
        } else {
            released = Array(tasks.values)
            tasks.removeAll()
        }
        if tasks.isEmpty {
            idleTimer?.cancel()
            idleTimer = nil
        }
        guard !released.isEmpty else { return }
        Task.detached(priority: .utility) { withExtendedLifetime(released) {} }
    }

    public var loadedFunctions: [String] {
        tasks.keys.sorted()
    }

    private nonisolated func selected(_ names: [String]?) throws -> [Manifest.Function] {
        guard let names else { return functions }
        return try names.map { name in
            guard let function = functions.first(where: { $0.name == name }) else {
                throw GemmbeddingsError.invalidAsset("no function \(name); the model has \(functions.map(\.name))")
            }
            return function
        }
    }

    func model(_ name: String) async throws -> MLModel {
        touch()
        let task: Task<LoadedModel, any Error>
        if let existing = tasks[name] {
            task = existing
        } else {
            let (url, units) = try await location(of: name)
            if let existing = tasks[name] {
                task = existing
            } else {
                let created = Task {
                    let configuration = MLModelConfiguration()
                    configuration.computeUnits = units
                    return LoadedModel(model: try await MLModel.load(contentsOf: url, configuration: configuration))
                }
                tasks[name] = created
                task = created
            }
        }
        do {
            let loaded = try await task.value.model
            touch()
            return loaded
        } catch {
            if tasks[name] == task { tasks[name] = nil }
            throw error
        }
    }

    private func location(of name: String) async throws -> (URL, MLComputeUnits) {
        if name == Self.visionModel { return (try await visionAssets().modelURL, visionComputeUnits) }
        if name == Self.audioModel { return (try await audioAssets().modelURL, audioComputeUnits) }
        let compiled = ModelStore.compiledURL(size: name, in: directory)
        guard FileManager.default.fileExists(atPath: compiled.path) else {
            throw GemmbeddingsError.notInstalled(name)
        }
        return (compiled, computeUnits)
    }

    private func touch() {
        idleTimer?.cancel()
        idleTimer = nil
        guard let idleUnload, !tasks.isEmpty else { return }
        idleTimer = Task(priority: .utility) { [weak self, idleUnload] in
            try? await Task.sleep(for: idleUnload)
            await self?.unloadIfExpired()
        }
    }

    private func unloadIfExpired() {
        guard !Task.isCancelled else { return }
        unload()
    }

    nonisolated func encode(_ function: Manifest.Function, sequences: [Sequence]) async throws -> [[Float]] {
        let S = function.tokens
        let sequences = sequences.map { $0.prefix(S) }
        let model = try await model(function.name)
        let inputs = try Inputs(S: S, slots: function.slots)
        var offset = 0
        var segments: [(offset: Int, count: Int)] = []
        for (slot, sequence) in sequences.enumerated() {
            let count = sequence.count
            var at = offset
            for piece in sequence.pieces {
                switch piece {
                case .tokens(let ids):
                    table.writeChannelsFirst(ids, to: inputs.embeds, offset: at, stride: S)
                    at += ids.count
                case .soft(let soft):
                    soft.write(to: inputs.embeds, offset: at, stride: S)
                    at += soft.count
                }
            }
            (inputs.pool + slot * S + offset).update(repeating: Float16(1 / Float(count)), count: count)
            for key in offset..<(offset + count) {
                (inputs.bias + key * S + offset).update(repeating: 0, count: count)
            }
            segments.append((offset, count))
            offset += count
        }
        for position in offset..<S { inputs.bias[position * S + position] = 0 }
        table.writeChannelsFirst(
            [Int32](repeating: tokenizer.padId, count: S - offset), to: inputs.embeds, offset: offset, stride: S)
        rope.write(segments, into: inputs)
        let output = try await model.prediction(from: inputs.provider)
        guard let embedding = output.featureValue(for: "embedding")?.multiArrayValue,
              embedding.count == Self.nativeDimensions * function.slots
        else { throw GemmbeddingsError.predictionFailed("\(function.name) returned no [768, \(function.slots)] embedding") }
        return Self.columns(of: embedding, count: sequences.count)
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

struct Sequence: Sendable {
    enum Piece {
        case tokens([Int32])
        case soft(SoftTokens)
    }

    var pieces: [Piece]

    init(tokens: [Int32]) {
        pieces = [.tokens(tokens)]
    }

    init(pieces: [Piece]) {
        self.pieces = pieces
    }

    var count: Int {
        pieces.reduce(0) { total, piece in
            switch piece {
            case .tokens(let ids): total + ids.count
            case .soft(let soft): total + soft.count
            }
        }
    }

    func prefix(_ limit: Int) -> Sequence {
        var remaining = limit
        var kept: [Piece] = []
        for piece in pieces where remaining > 0 {
            switch piece {
            case .tokens(let ids):
                kept.append(.tokens(Array(ids.prefix(remaining))))
                remaining -= min(ids.count, remaining)
            case .soft(let soft):
                guard soft.count <= remaining else { return Sequence(pieces: kept) }
                kept.append(piece)
                remaining -= soft.count
            }
        }
        return Sequence(pieces: kept)
    }
}

struct SoftTokens: @unchecked Sendable {
    let array: MLMultiArray
    let count: Int
    let channelAxis: Int
    let tokenAxis: Int

    func write(to destination: UnsafeMutablePointer<Float16>, offset: Int, stride: Int) {
        let channelStride = array.strides[channelAxis].intValue
        let tokenStride = array.strides[tokenAxis].intValue
        let channels = array.shape[channelAxis].intValue
        if array.dataType == .float16 {
            let source = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<channels {
                for i in 0..<count { destination[c * stride + offset + i] = source[c * channelStride + i * tokenStride] }
            }
        } else {
            let source = array.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<channels {
                for i in 0..<count {
                    destination[c * stride + offset + i] = Float16(source[c * channelStride + i * tokenStride])
                }
            }
        }
    }
}

private final class MemoryPressure: @unchecked Sendable {
    private let source: any DispatchSourceMemoryPressure

    init() {
        source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical], queue: .global(qos: .utility)
        )
    }

    func start(_ handler: @escaping @Sendable () -> Void) {
        source.setEventHandler(handler: handler)
        source.resume()
    }

    deinit {
        source.cancel()
    }
}

struct LoadedModel: @unchecked Sendable {
    let model: MLModel
}
