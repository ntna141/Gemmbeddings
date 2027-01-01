@preconcurrency import CoreML
import Darwin
import Foundation
import OSLog

private let log = Logger(subsystem: "Gemmbeddings", category: "Embedder")

enum ModelKey: Hashable, Sendable {
    case text(String)
    case vision
    case audio

    var name: String {
        switch self {
        case .text(let name): name
        case .vision: Embedder.visionModel
        case .audio: Embedder.audioModel
        }
    }

    init?(validating name: String, functions: [Manifest.Function]) {
        if name == Embedder.visionModel {
            self = .vision
        } else if name == Embedder.audioModel {
            self = .audio
        } else if functions.contains(where: { $0.name == name }) {
            self = .text(name)
        } else {
            return nil
        }
    }
}

public actor Embedder {
    public struct Configuration: Sendable, Equatable {
        public var dimensions: Dimensions
        public var textComputeUnits: MLComputeUnits
        public var visionComputeUnits: MLComputeUnits
        public var audioComputeUnits: MLComputeUnits
        public var maxPreparationMemory: Int
        public var maxLoadedTextModels: Int?
        public var maxLoadedVisionModels: Int?
        public var idleUnload: Duration?
        public var unloadOnMemoryPressure: Bool

        public init(
            dimensions: Dimensions = .d512,
            textComputeUnits: MLComputeUnits = .cpuAndNeuralEngine,
            visionComputeUnits: MLComputeUnits = .cpuAndNeuralEngine,
            audioComputeUnits: MLComputeUnits = .cpuAndNeuralEngine,
            maxPreparationMemory: Int = 512 << 20,
            maxLoadedTextModels: Int? = nil,
            maxLoadedVisionModels: Int? = nil,
            idleUnload: Duration? = .seconds(60),
            unloadOnMemoryPressure: Bool = true
        ) {
            self.dimensions = dimensions
            self.textComputeUnits = textComputeUnits
            self.visionComputeUnits = visionComputeUnits
            self.audioComputeUnits = audioComputeUnits
            self.maxPreparationMemory = maxPreparationMemory
            self.maxLoadedTextModels = maxLoadedTextModels
            self.maxLoadedVisionModels = maxLoadedVisionModels
            self.idleUnload = idleUnload
            self.unloadOnMemoryPressure = unloadOnMemoryPressure
        }
    }

    public enum Resource: Hashable, Sendable, Comparable {
        case text(tokens: Int)
        case vision
        case audio

        public static func < (lhs: Resource, rhs: Resource) -> Bool {
            switch (lhs, rhs) {
            case (.text(let a), .text(let b)): a < b
            case (.text, _): true
            case (_, .text): false
            case (.vision, .audio): true
            default: false
            }
        }
    }

    static let nativeDimensions = 768
    static let mediaTokenOverhead = 4

    public nonisolated let configuration: Configuration
    public nonisolated var dimensions: Dimensions { configuration.dimensions }
    nonisolated let tokenizer: GemmaTokenizer
    nonisolated let functions: [Manifest.Function]
    public nonisolated var maxTokens: Int { functions.last!.tokens }
    public nonisolated var installedMaxTokens: Int? { try? largestAvailable(installedFunctions) }

    nonisolated let table: TokenTable
    nonisolated let directory: URL
    nonisolated var computeUnits: MLComputeUnits { configuration.textComputeUnits }
    nonisolated var visionComputeUnits: MLComputeUnits { configuration.visionComputeUnits }
    nonisolated var audioComputeUnits: MLComputeUnits { configuration.audioComputeUnits }
    nonisolated var maxPreparationMemory: Int { configuration.maxPreparationMemory }
    nonisolated var idleUnload: Duration? { configuration.idleUnload }

    private var textModels: [String: Task<LoadedModel, any Error>] = [:]
    private var textOrder: [String] = []
    private var inputPool: [String: [Inputs]] = [:]
    private var visionAssetsTask: Task<VisionAssets, any Error>?
    private var visionModels: [Int: Task<LoadedModel, any Error>] = [:]
    private var visionOrder: [Int] = []
    private var audioTask: Task<(LoadedModel, AudioAssets), any Error>?
    private var rope: RopeTables?
    private var activeCalls = 0
    private var evictWhenIdle = false
    private var idleTimer: Task<Void, Never>?
    private nonisolated let pressure: MemoryPressure?

    private init(
        configuration: Configuration, tokenizer: GemmaTokenizer, functions: [Manifest.Function], table: TokenTable,
        directory: URL
    ) {
        self.configuration = configuration
        self.tokenizer = tokenizer
        self.functions = functions
        self.table = table
        self.directory = directory
        let watcher = configuration.unloadOnMemoryPressure ? MemoryPressure() : nil
        pressure = watcher
        if let watcher {
            watcher.start { [weak self] in
                Task { await self?.memoryPressure() }
            }
        }
    }

    deinit {
        idleTimer?.cancel()
    }

    @concurrent public static func load(
        from directory: URL, configuration: Configuration = .init()
    ) async throws -> Embedder {
        try await ModelStore.compileIfNeeded(.text, directory: directory)
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let tokenizer = try GemmaTokenizer(url: directory.appendingPathComponent(ModelStore.tokenizerFile))
        let table = try TokenTable(url: directory.appendingPathComponent(ModelStore.tableFile))
        return Embedder(
            configuration: configuration, tokenizer: tokenizer, functions: manifest.functions.sorted { $0.tokens < $1.tokens },
            table: table, directory: directory)
    }

    @concurrent public static func load(
        for capabilities: [Capability],
        from remote: URL = ModelStore.defaultSource,
        in directory: URL = ModelStore.defaultDirectory,
        configuration: Configuration = .init(),
        preload: Bool = false,
        session: URLSession? = nil,
        headers: [String: String] = [:],
        progress: (@Sendable (ModelStore.SetupStep) -> Void)? = nil
    ) async throws -> Embedder {
        try await ModelStore.prepare(
            capabilities, from: remote, to: directory, configuration: configuration,
            session: session, headers: headers, progress: progress)
        let embedder = try await load(from: directory, configuration: configuration)
        if preload {
            try await embedder.load(capabilities)
        }
        return embedder
    }

    @concurrent public static func loadIfInstalled(
        for capabilities: [Capability],
        in directory: URL = ModelStore.defaultDirectory,
        configuration: Configuration = .init()
    ) async throws -> Embedder? {
        guard ModelStore.isInstalled(capabilities, in: directory) else { return nil }
        return try await load(from: directory, configuration: configuration)
    }

    public nonisolated func isInstalled(_ capability: Capability) -> Bool {
        isInstalled([capability])
    }

    public nonisolated func isInstalled(_ capabilities: [Capability]) -> Bool {
        ModelStore.isInstalled(capabilities, in: directory)
    }

    @concurrent public static func pageCount(ofPDFAt url: URL) async throws -> Int {
        try ImageSource.pageCount(at: url)
    }

    @concurrent public func embed(_ input: Input) async throws -> [Float] {
        try await single(Item(input))
    }

    public nonisolated func embeddings(_ inputs: [Input]) -> Embeddings {
        embeddings(items: inputs.map(Item.init))
    }

    public nonisolated func embeddings(
        pdfAt url: URL, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize
    ) -> Embeddings {
        embeddings {
            try Input.pdfPages(of: url, detail: detail, truncation: truncation).map(Item.init)
        }
    }

    @concurrent public func tokenCount(of input: Input) async throws -> Int {
        try tokens(in: Item(input))
    }

    @concurrent public func willTruncate(_ input: Input) async throws -> Bool {
        let item = Item(input)
        if try audioTruncates(in: item) { return true }
        let limit = try limit(for: input.truncation, available: installedFunctions)
        return try tokens(in: item, upTo: limit + 1) > limit
    }

    nonisolated var functionNames: [String] { functions.map(\.name) }

    public nonisolated var installedResources: Set<Resource> {
        var resources = Set(
            functions.filter {
                FileManager.default.fileExists(atPath: ModelStore.compiledURL(size: $0.name, in: directory).path)
            }.map { Resource.text(tokens: $0.tokens) }
        )
        if ModelStore.hasInstalledVision(in: directory) { resources.insert(.vision) }
        if ModelStore.isInstalled(.audio, in: directory) { resources.insert(.audio) }
        return resources
    }

    public var loadedResources: Set<Resource> {
        Set(loadedKeys.compactMap { resource(for: $0) })
    }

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

    @concurrent public func load(resources: [Resource]) async throws {
        let keys = try resources.map(key(for:))
        try await withUse { try await self.load(keys: keys) }
    }

    public func unload(resources: [Resource]) {
        let keys = resources.compactMap { try? key(for: $0) }
        unload(keys: keys)
    }

    public func unload() {
        evictWhenIdle = false
        var keys = loadedKeys
        if visionModels.isEmpty, visionAssetsTask != nil { keys.append(.vision) }
        unload(keys: keys)
    }

    @concurrent func load(names: [String]? = nil) async throws {
        try await load(keys: try selectedKeys(names))
    }

    func unload(names: [String]? = nil) {
        guard let names else { return unload() }
        unload(keys: names.compactMap { ModelKey(validating: $0, functions: functions) })
    }

    @concurrent private func load(keys: [ModelKey]) async throws {
        try await withThrowingTaskGroup(of: Void.self) { group in
            for key in keys {
                group.addTask {
                    switch key {
                    case .text(let name): _ = try await self.textModel(name)
                    case .vision: try await self.loadVision(for: [.images])
                    case .audio: _ = try await self.audioResource()
                    }
                }
            }
            try await group.waitForAll()
        }
    }

    private func unload(keys: [ModelKey]) {
        let released = keys.compactMap(evict)
        pruneRope()
        syncIdleTimer()
        guard !released.isEmpty else { return }
        log.debug("unloaded \(keys.map(\.name).joined(separator: ", "), privacy: .public)")
        releaseInBackground(released)
    }

    var loadedKeys: [ModelKey] {
        var keys = textModels.keys.map(ModelKey.text)
        if !visionModels.isEmpty { keys.append(.vision) }
        if audioTask != nil { keys.append(.audio) }
        return keys
    }

    private nonisolated func key(for resource: Resource) throws -> ModelKey {
        switch resource {
        case .text(let tokens):
            guard let function = functions.first(where: { $0.tokens == tokens }) else {
                throw GemmbeddingsError.invalidAsset("no text model for \(tokens) tokens; available: \(functions.map(\.tokens))")
            }
            return .text(function.name)
        case .vision:
            return .vision
        case .audio:
            return .audio
        }
    }

    private nonisolated func resource(for key: ModelKey) -> Resource? {
        switch key {
        case .text(let name): functions.first { $0.name == name }.map { .text(tokens: $0.tokens) }
        case .vision: .vision
        case .audio: .audio
        }
    }

    private func evict(_ key: ModelKey) -> (any Sendable)? {
        switch key {
        case .text(let function):
            textOrder.removeAll { $0 == function }
            let pooled = inputPool.removeValue(forKey: function)
            let task = textModels.removeValue(forKey: function)
            guard task != nil || pooled != nil else { return nil }
            return (task, pooled)
        case .vision:
            let models = visionModels
            let assets = visionAssetsTask
            visionModels = [:]
            visionOrder = []
            visionAssetsTask = nil
            guard !models.isEmpty || assets != nil else { return nil }
            return (models, assets)
        case .audio:
            defer { audioTask = nil }
            return audioTask
        }
    }

    static func touch<Key: Equatable>(_ key: Key, in order: inout [Key], limit: Int?) -> Key? {
        guard let limit else { return nil }
        order.removeAll { $0 == key }
        order.append(key)
        return order.count > max(1, limit) ? order.removeFirst() : nil
    }

    private func touchTextModel(_ name: String) {
        if let oldest = Self.touch(name, in: &textOrder, limit: configuration.maxLoadedTextModels) {
            unload(keys: [.text(oldest)])
        }
    }

    private func checkoutText(_ function: Manifest.Function) async throws -> (LoadedModel, RopeTables, Inputs) {
        let directory = self.directory
        let computeUnits = self.computeUnits
        let loaded = try await cached(
            get: { textModels[function.name] },
            set: {
                textModels[function.name] = $0
                if $0 == nil { textOrder.removeAll { $0 == function.name } }
            },
            touch: { touchTextModel(function.name) },
            load: { try await Self.loadTextModel(name: function.name, directory: directory, computeUnits: computeUnits) }
        )
        let inputs: Inputs
        if var bucket = inputPool[function.name], let reused = bucket.popLast() {
            inputPool[function.name] = bucket.isEmpty ? nil : bucket
            reused.reset()
            inputs = reused
        } else {
            inputs = try Inputs(S: function.tokens, slots: function.slots)
        }
        return (loaded, ropeTables(), inputs)
    }

    private func returnInputs(_ inputs: Inputs, for name: String) {
        guard textModels[name] != nil else { return }
        var bucket = inputPool[name] ?? []
        guard bucket.count < Self.textCallsInFlight else { return }
        bucket.append(inputs)
        inputPool[name] = bucket
    }

    func withUse(_ operation: @Sendable () async throws -> Void) async throws {
        activeCalls += 1
        syncIdleTimer()
        defer { endUse() }
        try await operation()
    }

    private func endUse() {
        activeCalls -= 1
        guard activeCalls == 0 else { return }
        if evictWhenIdle {
            memoryPressure()
        } else {
            syncIdleTimer()
        }
    }

    func textModel(_ name: String) async throws -> (MLModel, RopeTables) {
        let directory = self.directory
        let computeUnits = self.computeUnits
        let loaded = try await cached(
            get: { textModels[name] },
            set: {
                textModels[name] = $0
                if $0 == nil { textOrder.removeAll { $0 == name } }
            },
            touch: { touchTextModel(name) },
            load: { try await Self.loadTextModel(name: name, directory: directory, computeUnits: computeUnits) }
        )
        return (loaded.model, ropeTables())
    }

    func visionAssets() async throws -> VisionAssets {
        let directory = self.directory
        return try await cached(
            get: { visionAssetsTask },
            set: { visionAssetsTask = $0 },
            load: { try await Self.loadVisionAssets(in: directory) }
        )
    }

    private func touchVisionModel(_ key: Int) {
        if let oldest = Self.touch(key, in: &visionOrder, limit: configuration.maxLoadedVisionModels) {
            unloadVision(budget: oldest)
        }
    }

    private func releaseInBackground(_ released: [any Sendable]) {
        let box = ReleaseBox(released)
        Task.detached(priority: .utility) {
            box.items.removeAll(keepingCapacity: false)
            malloc_zone_pressure_relief(nil, 0)
            try? await Task.sleep(for: .milliseconds(250))
            malloc_zone_pressure_relief(nil, 0)
        }
    }

    func visionModel(for budget: Int) async throws -> LoadedModel {
        let assets = try await visionAssets()
        guard let url = assets.budgetURLs[budget] else {
            throw ImageDetail.budgets.contains(budget)
                ? GemmbeddingsError.notInstalled("vision_\(budget)")
                : GemmbeddingsError.invalidAsset("vision model has no \(budget)-token budget")
        }
        let units = visionComputeUnits
        let loaded = try await cached(
            get: { visionModels[budget] },
            set: {
                visionModels[budget] = $0
                if $0 == nil { visionOrder.removeAll { $0 == budget } }
            },
            touch: { touchVisionModel(budget) },
            load: { try await Self.loadModel(at: url, computeUnits: units) }
        )
        return loaded
    }

    @concurrent func loadVision(budget: Int) async throws {
        _ = try await visionModel(for: budget)
    }

    func unloadVision(budget: Int) {
        visionOrder.removeAll { $0 == budget }
        guard let task = visionModels.removeValue(forKey: budget) else { return }
        if visionModels.isEmpty { visionAssetsTask = nil }
        syncIdleTimer()
        releaseInBackground([task])
    }

    @concurrent func loadVision(for capabilities: [Capability]) async throws {
        let assets = try await visionAssets()
        let budgets = Self.visionBudgets(for: capabilities, among: assets.budgets)
        for budget in budgets {
            _ = try await visionModel(for: budget)
        }
    }

    func audioResource() async throws -> (LoadedModel, AudioAssets) {
        let directory = self.directory
        let computeUnits = self.audioComputeUnits
        return try await cached(
            get: { audioTask },
            set: { audioTask = $0 },
            load: { try await Self.loadAudio(directory: directory, computeUnits: computeUnits) }
        )
    }

    private func cached<Value: Sendable>(
        get: () -> Task<Value, any Error>?,
        set: (Task<Value, any Error>?) -> Void,
        touch: () -> Void = {},
        load: @escaping @Sendable () async throws -> Value
    ) async throws -> Value {
        let task: Task<Value, any Error>
        if let existing = get() {
            task = existing
        } else {
            let created = Task<Value, any Error> { try await load() }
            set(created)
            task = created
        }
        do {
            let loaded = try await task.value
            if get() == task {
                touch()
                syncIdleTimer(reset: true)
            }
            return loaded
        } catch {
            if get() == task {
                set(nil)
                pruneRope()
                syncIdleTimer()
            }
            throw error
        }
    }

    var hasLoadedResources: Bool {
        !textModels.isEmpty || !visionModels.isEmpty || visionAssetsTask != nil || audioTask != nil
    }

    private func ropeTables() -> RopeTables {
        if let rope { return rope }
        let made = RopeTables(maxPosition: functions.last!.tokens)
        rope = made
        return made
    }

    private func pruneRope() {
        if textModels.isEmpty {
            rope = nil
        }
    }

    private func syncIdleTimer(reset: Bool = false) {
        guard activeCalls == 0, let idleUnload, hasLoadedResources else {
            idleTimer?.cancel()
            idleTimer = nil
            return
        }
        if reset {
            idleTimer?.cancel()
            idleTimer = nil
        }
        guard idleTimer == nil else { return }
        idleTimer = Task(priority: .utility) { [weak self, idleUnload] in
            try? await Task.sleep(for: idleUnload)
            await self?.unloadIfExpired()
        }
    }

    private func unloadIfExpired() {
        guard !Task.isCancelled, activeCalls == 0 else { return }
        log.info("unloading models after idle timeout")
        unload()
    }

    func memoryPressure() {
        guard configuration.unloadOnMemoryPressure else { return }
        guard activeCalls == 0 else {
            evictWhenIdle = true
            return
        }
        evictWhenIdle = false
        guard hasLoadedResources else { return }
        log.notice("unloading models after memory pressure")
        unload()
    }

    private nonisolated func selectedKeys(_ names: [String]?) throws -> [ModelKey] {
        guard let names else { return functions.map { .text($0.name) } }
        return try names.map { name in
            guard let key = ModelKey(validating: name, functions: functions) else {
                throw GemmbeddingsError.invalidAsset("no function \(name); the model has \(functions.map(\.name))")
            }
            return key
        }
    }

    @concurrent private static func loadModel(at url: URL, computeUnits: MLComputeUnits) async throws -> LoadedModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let model = try await MLModel.load(contentsOf: url, configuration: configuration)
        log.debug("loaded \(url.lastPathComponent, privacy: .public)")
        return LoadedModel(model: model)
    }

    @concurrent private static func loadTextModel(
        name: String, directory: URL, computeUnits: MLComputeUnits
    ) async throws -> LoadedModel {
        let compiled = ModelStore.compiledURL(size: name, in: directory)
        guard FileManager.default.fileExists(atPath: compiled.path) else {
            throw GemmbeddingsError.notInstalled(name)
        }
        return try await loadModel(at: compiled, computeUnits: computeUnits)
    }

    @concurrent private static func loadAudio(
        directory: URL, computeUnits: MLComputeUnits
    ) async throws -> (LoadedModel, AudioAssets) {
        let assets = try await loadAudioAssets(in: directory)
        return (try await loadModel(at: assets.modelURL, computeUnits: computeUnits), assets)
    }

    nonisolated func encode(_ function: Manifest.Function, sequences: [Sequence]) async throws -> [[Float]] {
        let S = function.tokens
        let sequences = sequences.map { $0.prefix(S) }
        let (loaded, rope, inputs) = try await checkoutText(function)
        do {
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
            table.fillChannelsFirst(
                tokenizer.padId, count: S - offset, to: inputs.embeds, offset: offset, stride: S)
            rope.write(segments, into: inputs)
            let output = try await loaded.model.prediction(from: inputs.provider)
            guard let embedding = output.featureValue(for: "embedding")?.multiArrayValue,
                  embedding.count == Self.nativeDimensions * function.slots
            else { throw GemmbeddingsError.predictionFailed("\(function.name) returned no [768, \(function.slots)] embedding") }
            let result = Self.columns(of: embedding, count: sequences.count)
            await returnInputs(inputs, for: function.name)
            return result
        } catch {
            await returnInputs(inputs, for: function.name)
            throw error
        }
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

extension MLMultiArray {
    static func contiguousFloat16(shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        var expected = 1
        for (dimension, stride) in zip(shape, array.strides.map(\.intValue)).reversed() {
            if dimension > 1 && stride != expected {
                throw GemmbeddingsError.predictionFailed("non-contiguous MLMultiArray strides for shape \(shape)")
            }
            expected *= dimension
        }
        return array
    }
}

struct Inputs: @unchecked Sendable {
    let S: Int
    let slots: Int
    let arrays: [String: MLMultiArray]
    let provider: MLDictionaryFeatureProvider
    let embeds, bias, cosLocal, sinLocal, cosGlobal, sinGlobal, pool: UnsafeMutablePointer<Float16>

    init(S: Int, slots: Int) throws {
        self.S = S
        self.slots = slots
        func array(_ shape: [Int]) throws -> MLMultiArray {
            let a = try MLMultiArray.contiguousFloat16(shape: shape)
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
        provider = try MLDictionaryFeatureProvider(dictionary: arrays.mapValues { MLFeatureValue(multiArray: $0) })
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

    func reset() {
        bias.update(repeating: -10_000, count: S * S)
        memset(pool, 0, slots * S * 2)
        memset(cosLocal, 0, 256 * S * 2)
        memset(sinLocal, 0, 256 * S * 2)
        memset(cosGlobal, 0, 512 * S * 2)
        memset(sinGlobal, 0, 512 * S * 2)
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
            if tokenStride == 1 {
                for c in 0..<channels {
                    (destination + c * stride + offset).update(from: source + c * channelStride, count: count)
                }
            } else {
                for c in 0..<channels {
                    for i in 0..<count { destination[c * stride + offset + i] = source[c * channelStride + i * tokenStride] }
                }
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

private final class ReleaseBox: @unchecked Sendable {
    var items: [any Sendable]

    init(_ items: [any Sendable]) {
        self.items = items
    }
}

struct LoadedModel: @unchecked Sendable {
    let model: MLModel
}
