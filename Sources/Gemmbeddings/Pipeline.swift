@preconcurrency import CoreGraphics
@preconcurrency import CoreML
import Foundation
import ImageIO
import Synchronization

public enum Truncation: Sendable, Hashable {
    case toLoadedSize
    case toModelMax
    case none
}

public struct Input: Sendable {
    public var parts: [Part]
    public var prompt: Prompt
    public var detail: ImageDetail
    public var truncation: Truncation

    public init(_ parts: [Part], prompt: Prompt = .none, detail: ImageDetail = .auto, truncation: Truncation = .toModelMax) {
        self.parts = parts
        self.prompt = prompt
        self.detail = detail
        self.truncation = truncation
    }

    public static func query(_ text: String) -> Input {
        Input([.text(text)], prompt: .searchQuery, truncation: .toLoadedSize)
    }

    public static func document(_ text: String, title: String? = nil) -> Input {
        Input([.text(text)], prompt: .document(title: title))
    }

    public static func text(_ text: String, prompt: Prompt) -> Input {
        Input([.text(text)], prompt: prompt)
    }

    public static func image(_ url: URL, detail: ImageDetail = .auto) -> Input {
        Input([.imageFile(url)], detail: detail)
    }

    public static func image(_ image: CGImage, detail: ImageDetail = .auto) -> Input {
        Input([.image(image)], detail: detail)
    }

    public static func pdfPage(_ url: URL, page: Int, detail: ImageDetail = .auto) -> Input {
        Input([.pdfPage(url, page: page)], detail: detail)
    }
}

public struct Embedding: Sendable {
    public let index: Int
    public let result: Result<[Float], any Error>
}

public struct Embeddings: AsyncSequence, Sendable {
    public typealias Element = Embedding

    let stream: AsyncThrowingStream<Embedding, any Error>

    public func makeAsyncIterator() -> AsyncThrowingStream<Embedding, any Error>.Iterator {
        stream.makeAsyncIterator()
    }

    public func collect() async throws -> [Result<[Float], any Error>] {
        var results: [Int: Result<[Float], any Error>] = [:]
        for try await embedding in stream { results[embedding.index] = embedding.result }
        try Task.checkCancellation()
        return try (0..<results.count).map { index in
            guard let result = results[index] else { throw GemmbeddingsError.predictionFailed("input \(index) produced no result") }
            return result
        }
    }

    public func vectors() async throws -> [[Float]] {
        try await collect().map { try $0.get() }
    }
}

enum Element: Sendable {
    case text(String)
    case image(ImageInput)
}

struct Item: Sendable {
    var elements: [Element]
    var prompt: Prompt
    var detail: ImageDetail
    var truncation: Truncation

    init(_ input: Input) {
        let page = input.detail == .auto ? ImageDetail.maximum : input.detail
        let pixels = page.tokens! * 9 * 16 * 16 * 4
        elements = input.parts.map { part in
            switch part {
            case .text(let text): .text(text)
            case .image(let image): .image(.image(image))
            case .imageFile(let url): .image(.file(url))
            case .pdfPage(let url, let index): .image(.pdfPage(url, index: index, pixels: pixels))
            }
        }
        prompt = input.prompt
        detail = input.detail
        truncation = input.truncation
    }

    var images: [ImageInput] {
        elements.compactMap { if case .image(let source) = $0 { source } else { nil } }
    }
}

private struct Cost: Sendable {
    let preparing: Int
    let inputs: Int
}

private enum Event: Sendable {
    case prepared(item: Int, image: Int, VisionInputs, Cost)
    case prepareFailed(item: Int, any Error, Cost)
    case vision(item: Int, image: Int, SoftTokens, Cost)
    case text([(item: Int, vector: [Float])])
}

private struct Progress {
    var soft: [SoftTokens?]
    var remaining: Int
    var failed = false
}

private final class Collected: Sendable {
    let results = Mutex<[Int: Result<[Float], any Error>]>([:])
}

extension Embedder {
    static let textCallsInFlight = 4
    static let preparedAhead = 4

    func embeddings(items: [Item]) -> Embeddings {
        embeddings { items }
    }

    func embeddings(items makeItems: @escaping @Sendable () throws -> [Item]) -> Embeddings {
        let stream = AsyncThrowingStream<Embedding, any Error> { continuation in
            let task = Task {
                do {
                    try await self.run(try makeItems()) { _ = continuation.yield($0) }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return Embeddings(stream: stream)
    }

    @concurrent func single(_ item: Item) async throws -> [Float] {
        let collected = Collected()
        try await run([item]) { embedding in collected.results.withLock { $0[embedding.index] = embedding.result } }
        guard let result = collected.results.withLock({ $0[0] }) else {
            throw GemmbeddingsError.predictionFailed("the input produced no result")
        }
        return try result.get()
    }

    @concurrent func run(_ items: [Item], emit: @escaping @Sendable (Embedding) -> Void) async throws {
        guard !items.isEmpty else { return }
        let needsVision = items.contains { !$0.images.isEmpty }
        let assets = needsVision ? try await visionAssets() : nil
        let visionModel = needsVision ? LoadedModel(model: try await model(Self.visionModel)) : nil
        let loaded = Set(loadedFunctions)
        let cap = maxPreparationMemory
        let parallel = max(1, ProcessInfo.processInfo.activeProcessorCount - 1)

        var progress = items.map { Progress(soft: Array(repeating: nil, count: $0.images.count), remaining: $0.images.count) }
        var order: [(item: Int, image: Int)] = []
        var ready: [(item: Int, sequence: Sequence)] = []
        var rejected = 0
        for (index, item) in items.enumerated() {
            if item.images.isEmpty {
                do {
                    ready.append((index, try sequence(for: item, soft: [], loaded: loaded)))
                } catch let error as GemmbeddingsError where error.isPerItem {
                    rejected += 1
                    emit(Embedding(index: index, result: .failure(error)))
                }
            } else {
                order += item.images.indices.map { (index, $0) }
            }
        }

        try await withThrowingTaskGroup(of: Event.self) { group in
            var nextImage = 0
            var preparing = 0, preparingBytes = 0, inputsBytes = 0
            var prepared: [(item: Int, image: Int, inputs: VisionInputs, cost: Cost)] = []
            var visionRunning = false
            var textJobs: [(function: Manifest.Function, members: [(item: Int, sequence: Sequence)])] = []
            var textRunning = 0
            var finished = rejected

            while finished < items.count {
                try Task.checkCancellation()

                while nextImage < order.count, preparing < parallel, prepared.count + preparing < Self.preparedAhead {
                    let (item, image) = order[nextImage]
                    if progress[item].failed {
                        nextImage += 1
                        continue
                    }
                    let source = items[item].images[image]
                    let cost = Self.cost(of: source, detail: items[item].detail)
                    guard preparing == 0 || preparingBytes + inputsBytes + cost.preparing + cost.inputs <= cap else { break }
                    nextImage += 1
                    preparing += 1
                    preparingBytes += cost.preparing
                    inputsBytes += cost.inputs
                    let detail = items[item].detail
                    group.addTask {
                        do {
                            try Task.checkCancellation()
                            let inputs = try autoreleasepool { try Self.prepare(source, detail: detail, assets: assets!) }
                            return .prepared(item: item, image: image, inputs, cost)
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            return .prepareFailed(item: item, error, cost)
                        }
                    }
                }

                while !visionRunning, !prepared.isEmpty {
                    let job = prepared.removeFirst()
                    if progress[job.item].failed {
                        inputsBytes -= job.cost.inputs
                        continue
                    }
                    visionRunning = true
                    group.addTask {
                        try Task.checkCancellation()
                        let soft = try await Self.vision(visionModel!.model, job.inputs)
                        return .vision(item: job.item, image: job.image, soft, job.cost)
                    }
                }

                if textJobs.isEmpty, !ready.isEmpty, textRunning < Self.textCallsInFlight {
                    let jobs = try Self.plan(ready.map(\.sequence.count), functions: functions, loaded: loaded)
                    textJobs = jobs.map { job in (job.function, job.indexes.map { ready[$0] }) }
                    ready.removeAll()
                }
                while textRunning < Self.textCallsInFlight, !textJobs.isEmpty {
                    let job = textJobs.removeFirst()
                    textRunning += 1
                    group.addTask {
                        try Task.checkCancellation()
                        let vectors = try await self.encode(job.function, sequences: job.members.map(\.sequence))
                        return .text(Array(zip(job.members.map(\.item), vectors)).map { (item: $0.0, vector: $0.1) })
                    }
                }

                guard let event = try await group.next() else {
                    throw GemmbeddingsError.predictionFailed("pipeline stalled with \(items.count - finished) inputs left")
                }
                switch event {
                case .prepared(let item, let image, let inputs, let cost):
                    preparing -= 1
                    preparingBytes -= cost.preparing
                    if progress[item].failed {
                        inputsBytes -= cost.inputs
                    } else {
                        prepared.append((item, image, inputs, cost))
                    }
                case .prepareFailed(let item, let error, let cost):
                    preparing -= 1
                    preparingBytes -= cost.preparing
                    inputsBytes -= cost.inputs
                    if !progress[item].failed {
                        progress[item].failed = true
                        finished += 1
                        emit(Embedding(index: item, result: .failure(error)))
                    }
                case .vision(let item, let image, let soft, let cost):
                    visionRunning = false
                    inputsBytes -= cost.inputs
                    guard !progress[item].failed else { break }
                    progress[item].soft[image] = soft
                    progress[item].remaining -= 1
                    if progress[item].remaining == 0 {
                        let soft = progress[item].soft.map { $0! }
                        progress[item].soft = []
                        do {
                            ready.append((item, try sequence(for: items[item], soft: soft, loaded: loaded)))
                        } catch let error as GemmbeddingsError where error.isPerItem {
                            finished += 1
                            emit(Embedding(index: item, result: .failure(error)))
                        }
                    }
                case .text(let results):
                    textRunning -= 1
                    for (item, vector) in results {
                        finished += 1
                        emit(Embedding(index: item, result: .success(dimensions.truncate(vector))))
                    }
                }
            }
        }
    }

    func limit(for truncation: Truncation, loaded: Set<String>) throws -> Int {
        truncation == .toLoadedSize ? try largestLoaded(loaded) : maxTokens
    }

    func sequence(for item: Item, soft: [SoftTokens], loaded: Set<String>) throws -> Sequence {
        let limit = try limit(for: item.truncation, loaded: loaded)
        if soft.isEmpty, item.elements.count == 1, case .text(let text) = item.elements[0] {
            var ids = tokenizer.encode(item.prompt.apply(to: text), maxLength: limit + 1)
            if ids.count > limit {
                if item.truncation == .none { throw GemmbeddingsError.tooLong(limit: limit) }
                ids = Array(ids.prefix(limit - 1)) + [tokenizer.eosId]
            }
            return Sequence(tokens: ids)
        }
        var pieces: [Sequence.Piece] = [.tokens([tokenizer.bosId])]
        var prefix = item.prompt == .none ? "" : item.prompt.apply(to: "")
        var next = 0
        for element in item.elements {
            switch element {
            case .text(let text):
                pieces.append(.tokens(tokenizer.tokenize(prefix + text, limit: limit)))
                prefix = ""
            case .image:
                if !prefix.isEmpty {
                    pieces.append(.tokens(tokenizer.tokenize(prefix, limit: limit)))
                    prefix = ""
                }
                pieces.append(.tokens([Self.beginImage]))
                pieces.append(.soft(soft[next]))
                pieces.append(.tokens([Self.endImage]))
                next += 1
            }
        }
        if !prefix.isEmpty { pieces.append(.tokens(tokenizer.tokenize(prefix, limit: limit))) }
        let full = Sequence(pieces: pieces + [.tokens([tokenizer.eosId])])
        if item.truncation == .none, full.count > limit { throw GemmbeddingsError.tooLong(limit: limit) }
        return try fitted(full, limit: limit)
    }

    func tokens(in item: Item, upTo bound: Int = .max) throws -> Int {
        let count = { (text: String) in self.tokenizer.tokenize(text, limit: bound).count }
        if item.elements.count == 1, case .text(let text) = item.elements[0] {
            return count(item.prompt.apply(to: text)) + 2
        }
        var total = 2
        var prefix = item.prompt == .none ? "" : item.prompt.apply(to: "")
        for element in item.elements {
            switch element {
            case .text(let text):
                total += count(prefix + text)
                prefix = ""
            case .image(let source):
                if !prefix.isEmpty {
                    total += count(prefix)
                    prefix = ""
                }
                guard let (width, height) = source.pixelSize() else {
                    throw GemmbeddingsError.invalidAsset("could not read image size")
                }
                let target = VisionInputs.targetSize(
                    height: height, width: width, tokens: item.detail.tokens(width: width, height: height))
                let side = VisionInputs.patch * VisionInputs.pool
                total += 2 + (target.height / side) * (target.width / side)
            }
        }
        if !prefix.isEmpty { total += count(prefix) }
        return total
    }

    func largestLoaded(_ loaded: Set<String>) throws -> Int {
        guard let largest = functions.last(where: { loaded.contains($0.name) }) else {
            throw GemmbeddingsError.notLoaded(functions[0].name)
        }
        return largest.tokens
    }

    private func fitted(_ sequence: Sequence, limit: Int) throws -> Sequence {
        var excess = sequence.count - limit
        guard excess > 0 else { return sequence }
        var pieces = sequence.pieces
        let eos = pieces.removeLast()
        for index in pieces.indices.reversed() where excess > 0 {
            guard index > 0, case .tokens(let ids) = pieces[index], ids != [Self.beginImage], ids != [Self.endImage]
            else { continue }
            let cut = min(excess, ids.count)
            pieces[index] = .tokens(Array(ids.dropLast(cut)))
            excess -= cut
        }
        guard excess <= 0 else { throw GemmbeddingsError.tooLong(limit: limit) }
        return Sequence(pieces: pieces + [eos])
    }

    private static func cost(of source: ImageInput, detail: ImageDetail) -> Cost {
        let (width, height) = source.pixelSize() ?? (4096, 4096)
        let tokens = detail.tokens(width: width, height: height)
        let target = VisionInputs.targetSize(height: height, width: width, tokens: tokens)
        let patches = tokens * 9
        return Cost(
            preparing: width * height * 4 + target.width * height * 3 + target.width * target.height * 3,
            inputs: patches * 768 * 2 * 2 + patches * 64 * 2 * 2 + tokens * patches * 2 + patches * 2)
    }

    static func prepare(_ source: ImageInput, detail: ImageDetail, assets: VisionAssets) throws -> VisionInputs {
        let image = try source.decode()
        let tokens = detail.tokens(width: image.width, height: image.height)
        guard assets.budgets.contains(tokens) else {
            throw GemmbeddingsError.invalidAsset("vision model has no \(tokens)-token budget")
        }
        return try VisionInputs(image: try RGBImage(image), tokens: tokens, table: assets.positions)
    }

    static func vision(_ model: MLModel, _ inputs: VisionInputs) async throws -> SoftTokens {
        let output = try await model.prediction(from: inputs.provider)
        guard let array = output.featureValue(for: "soft_tokens")?.multiArrayValue,
              array.shape.count == 3, array.shape[1].intValue == inputs.budget
        else { throw GemmbeddingsError.predictionFailed("vision model returned no soft tokens") }
        return SoftTokens(array: array, count: inputs.tokens)
    }
}
