@preconcurrency import CoreGraphics
@preconcurrency import CoreML
import Foundation
import ImageIO

public enum Truncation: Sendable, Hashable {
    case toInstalledSize
    case toModelMax
    case none
}

public struct Input: Sendable {
    public var parts: [Part]
    public var prompt: Prompt
    public var detail: ImageDetail
    public var truncation: Truncation

    public init(
        _ parts: [Part], prompt: Prompt = .none, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize
    ) {
        self.parts = parts
        self.prompt = prompt
        self.detail = detail
        self.truncation = truncation
    }

    public static func query(_ text: String, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.text(text)], prompt: .searchQuery, truncation: truncation)
    }

    public static func document(_ text: String, title: String? = nil, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.text(text)], prompt: .document(title: title), truncation: truncation)
    }

    public static func text(_ text: String, prompt: Prompt, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.text(text)], prompt: prompt, truncation: truncation)
    }

    public static func image(_ url: URL, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.imageFile(url)], detail: detail, truncation: truncation)
    }

    public static func image(_ image: CGImage, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.image(image)], detail: detail, truncation: truncation)
    }

    public static func image(data: Data, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.imageData(data)], detail: detail, truncation: truncation)
    }

    public static func pdfPage(_ url: URL, page: Int, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.pdfPage(url, page: page)], detail: detail, truncation: truncation)
    }

    public static func pdfPages(
        of url: URL, detail: ImageDetail = .auto, truncation: Truncation = .toInstalledSize
    ) throws -> [Input] {
        let count = try ImageSource.pageCount(at: url)
        return (0..<count).map { .pdfPage(url, page: $0, detail: detail, truncation: truncation) }
    }

    public static func audio(_ url: URL, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.audioFile(url)], truncation: truncation)
    }

    public static func audio(samples: [Float], sampleRate: Double, truncation: Truncation = .toInstalledSize) -> Input {
        Input([.audio(samples, sampleRate: sampleRate)], truncation: truncation)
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
    case audio(AudioInput)
}

enum Media: Sendable {
    case image(ImageInput)
    case audio(AudioInput)
}

enum Prepared: @unchecked Sendable {
    case vision(VisionInputs)
    case audio(AudioInputs)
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
            case .imageData(let data): .image(.data(data))
            case .pdfPage(let url, let index): .image(.pdfPage(url, index: index, pixels: pixels))
            case .audio(let samples, let rate): .audio(.samples(samples, sampleRate: rate))
            case .audioFile(let url): .audio(.file(url))
            }
        }
        prompt = input.prompt
        detail = input.detail
        truncation = input.truncation
    }

    var media: [Media] {
        elements.compactMap { element in
            switch element {
            case .text: nil
            case .image(let source): .image(source)
            case .audio(let source): .audio(source)
            }
        }
    }
}

private struct Cost: Sendable {
    let preparing: Int
    let inputs: Int
}

private enum Event: Sendable {
    case prepared(item: Int, media: Int, Prepared, Cost)
    case prepareFailed(item: Int, any Error, Cost)
    case encoded(item: Int, media: Int, SoftTokens, Cost, audio: Bool)
    case text([(item: Int, vector: [Float])])
}

private struct Progress {
    var soft: [SoftTokens?]
    var remaining: Int
    var failed = false
}

extension Embedder {
    static let textCallsInFlight = 2
    static let preparedAhead = 4

    nonisolated func embeddings(items: [Item]) -> Embeddings {
        embeddings { items }
    }

    nonisolated func embeddings(items makeItems: @escaping @Sendable () throws -> [Item]) -> Embeddings {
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
        for try await embedding in embeddings(items: [item]) {
            return try embedding.result.get()
        }
        throw GemmbeddingsError.predictionFailed("the input produced no result")
    }

    @concurrent func run(_ items: [Item], emit: @escaping @Sendable (Embedding) -> Void) async throws {
        guard !items.isEmpty else { return }
        await beginUse()
        do {
            try await runActive(items, emit: emit)
            await endUse()
        } catch {
            await endUse()
            throw error
        }
    }

    @concurrent private func runActive(_ items: [Item], emit: @escaping @Sendable (Embedding) -> Void) async throws {
        let needsVision = items.contains { $0.media.contains { if case .image = $0 { true } else { false } } }
        let needsAudio = items.contains { $0.media.contains { if case .audio = $0 { true } else { false } } }
        let assets = needsVision ? try await visionAssets() : nil
        let audioLoaded = needsAudio ? try await audioResource() : nil
        let audioModel = audioLoaded?.0
        let audio = audioLoaded?.1
        let available = installedFunctions
        let maxImageBudget = maxImageBudget(for: available, visionBudgets: assets?.budgets)
        let cap = maxPreparationMemory
        let parallel = max(1, ProcessInfo.processInfo.activeProcessorCount - 1)

        var progress = items.map { Progress(soft: Array(repeating: nil, count: $0.media.count), remaining: $0.media.count) }
        var order: [(item: Int, image: Int)] = []
        var ready: [(item: Int, sequence: Sequence)] = []
        var rejected = 0
        for (index, item) in items.enumerated() {
            if item.media.isEmpty {
                do {
                    ready.append((index, try sequence(for: item, soft: [], available: available)))
                } catch let error as GemmbeddingsError where error.isPerItem {
                    rejected += 1
                    emit(Embedding(index: index, result: .failure(error)))
                }
            } else {
                order += item.media.indices.map { (index, $0) }
            }
        }

        try await withThrowingTaskGroup(of: Event.self) { group in
            var nextImage = 0
            var preparing = 0, preparingBytes = 0, inputsBytes = 0
            var preparedVision: [(item: Int, media: Int, inputs: VisionInputs, cost: Cost)] = []
            var preparedAudio: [(item: Int, media: Int, inputs: AudioInputs, cost: Cost)] = []
            var visionRunning = false, audioRunning = false
            var lastVisionBudget: Int?
            var textJobs: [(function: Manifest.Function, members: [(item: Int, sequence: Sequence)])] = []
            var textRunning = 0
            var finished = rejected

            while finished < items.count {
                try Task.checkCancellation()

                while nextImage < order.count, preparing < parallel,
                      preparedVision.count + preparedAudio.count + preparing < Self.preparedAhead {
                    let (item, image) = order[nextImage]
                    if progress[item].failed {
                        nextImage += 1
                        continue
                    }
                    let source = items[item].media[image]
                    let cost = Self.cost(of: source, detail: items[item].detail, maxImageBudget: maxImageBudget)
                    guard preparing == 0 || preparingBytes + inputsBytes + cost.preparing + cost.inputs <= cap else { break }
                    nextImage += 1
                    preparing += 1
                    preparingBytes += cost.preparing
                    inputsBytes += cost.inputs
                    let detail = items[item].detail
                    let truncation = items[item].truncation
                    group.addTask {
                        do {
                            try Task.checkCancellation()
                            let inputs: Prepared = try autoreleasepool {
                                switch source {
                                case .image(let image): .vision(try Self.prepare(image, detail: detail, maxBudget: maxImageBudget, assets: assets!))
                                case .audio(let clip): .audio(try Self.prepare(clip, truncation: truncation, assets: audio!))
                                }
                            }
                            return .prepared(item: item, media: image, inputs, cost)
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            return .prepareFailed(item: item, error, cost)
                        }
                    }
                }

                while !visionRunning, !preparedVision.isEmpty {
                    let pick = lastVisionBudget.flatMap { budget in
                        preparedVision.firstIndex { $0.inputs.budget == budget }
                    } ?? 0
                    let job = preparedVision.remove(at: pick)
                    if progress[job.item].failed {
                        inputsBytes -= job.cost.inputs
                        continue
                    }
                    lastVisionBudget = job.inputs.budget
                    visionRunning = true
                    group.addTask {
                        try Task.checkCancellation()
                        let model = try await self.visionModel(for: job.inputs.budget)
                        let soft = try await Self.vision(model.model, job.inputs)
                        return .encoded(item: job.item, media: job.media, soft, job.cost, audio: false)
                    }
                }

                while !audioRunning, !preparedAudio.isEmpty {
                    let job = preparedAudio.removeFirst()
                    if progress[job.item].failed {
                        inputsBytes -= job.cost.inputs
                        continue
                    }
                    audioRunning = true
                    group.addTask {
                        try Task.checkCancellation()
                        let soft = try await Self.encodeAudio(audioModel!.model, job.inputs)
                        return .encoded(item: job.item, media: job.media, soft, job.cost, audio: true)
                    }
                }

                if textJobs.isEmpty, !ready.isEmpty, textRunning < Self.textCallsInFlight {
                    let jobs = try Self.plan(ready.map(\.sequence.count), functions: functions, available: available)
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
                case .prepared(let item, let media, let inputs, let cost):
                    preparing -= 1
                    preparingBytes -= cost.preparing
                    if progress[item].failed {
                        inputsBytes -= cost.inputs
                    } else {
                        switch inputs {
                        case .vision(let vision): preparedVision.append((item, media, vision, cost))
                        case .audio(let clip): preparedAudio.append((item, media, clip, cost))
                        }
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
                case .encoded(let item, let media, let soft, let cost, let isAudio):
                    if isAudio { audioRunning = false } else { visionRunning = false }
                    inputsBytes -= cost.inputs
                    guard !progress[item].failed else { break }
                    progress[item].soft[media] = soft
                    progress[item].remaining -= 1
                    if progress[item].remaining == 0 {
                        let soft = progress[item].soft.map { $0! }
                        progress[item].soft = []
                        do {
                            ready.append((item, try sequence(for: items[item], soft: soft, available: available)))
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

    nonisolated func limit(for truncation: Truncation, available: Set<String>) throws -> Int {
        truncation == .toInstalledSize ? try largestAvailable(available) : maxTokens
    }

    nonisolated func sequence(for item: Item, soft: [SoftTokens], available: Set<String>) throws -> Sequence {
        let limit = try limit(for: item.truncation, available: available)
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
            case .image, .audio:
                if !prefix.isEmpty {
                    pieces.append(.tokens(tokenizer.tokenize(prefix, limit: limit)))
                    prefix = ""
                }
                let isAudio = if case .audio = element { true } else { false }
                pieces.append(.tokens([isAudio ? Self.beginAudio : Self.beginImage]))
                pieces.append(.soft(soft[next]))
                pieces.append(.tokens([isAudio ? Self.endAudio : Self.endImage]))
                next += 1
            }
        }
        if !prefix.isEmpty { pieces.append(.tokens(tokenizer.tokenize(prefix, limit: limit))) }
        let full = Sequence(pieces: pieces + [.tokens([tokenizer.eosId])])
        if item.truncation == .none, full.count > limit { throw GemmbeddingsError.tooLong(limit: limit) }
        return try fitted(full, limit: limit)
    }

    nonisolated func tokens(in item: Item, upTo bound: Int = .max) throws -> Int {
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
                guard let (width, height) = source.pixelSize(), width > 0, height > 0 else {
                    throw GemmbeddingsError.invalidAsset("could not read image size")
                }
                let visionBudgets = ModelStore.installedVisionBudgets(in: directory)
                let maxImageBudget = maxImageBudget(
                    for: installedFunctions, visionBudgets: visionBudgets.isEmpty ? nil : visionBudgets)
                let target = VisionInputs.targetSize(
                    height: height, width: width,
                    tokens: item.detail.tokens(width: width, height: height, maxBudget: maxImageBudget))
                let side = VisionInputs.patch * VisionInputs.pool
                total += 2 + (target.height / side) * (target.width / side)
            case .audio(let clip):
                if !prefix.isEmpty {
                    total += count(prefix)
                    prefix = ""
                }
                guard let samples = clip.sampleCount() else { throw GemmbeddingsError.invalidAsset("could not read audio length") }
                total += 2 + AudioFeatures.tokens(frames: AudioFeatures.validFrames(samples: samples))
            }
        }
        if !prefix.isEmpty { total += count(prefix) }
        return total
    }

    nonisolated func audioTruncates(in item: Item) throws -> Bool {
        for element in item.elements {
            guard case .audio(let clip) = element else { continue }
            guard let samples = clip.sampleCount() else { throw GemmbeddingsError.invalidAsset("could not read audio length") }
            if samples > AudioInput.maxSamples || AudioFeatures.validFrames(samples: samples) > Self.audioFrames { return true }
        }
        return false
    }

    nonisolated func maxImageBudget(for available: Set<String>, visionBudgets: [Int]? = nil) -> Int? {
        let textCap = (try? largestAvailable(available)).map { $0 - Self.mediaTokenOverhead }
        let visionCap = visionBudgets?.max()
        return [textCap, visionCap].compactMap { $0 }.min()
    }

    nonisolated func largestAvailable(_ available: Set<String>) throws -> Int {
        guard let largest = functions.last(where: { available.contains($0.name) }) else {
            throw GemmbeddingsError.notInstalled(functions[0].name)
        }
        return largest.tokens
    }

    private nonisolated func fitted(_ sequence: Sequence, limit: Int) throws -> Sequence {
        var excess = sequence.count - limit
        guard excess > 0 else { return sequence }
        var pieces = sequence.pieces
        let eos = pieces.removeLast()
        for index in pieces.indices.reversed() where excess > 0 {
            guard index > 0, case .tokens(let ids) = pieces[index],
                  ![[Self.beginImage], [Self.endImage], [Self.beginAudio], [Self.endAudio]].contains(ids)
            else { continue }
            let cut = min(excess, ids.count)
            pieces[index] = .tokens(Array(ids.dropLast(cut)))
            excess -= cut
        }
        guard excess <= 0 else { throw GemmbeddingsError.tooLong(limit: limit) }
        return Sequence(pieces: pieces + [eos])
    }

    private static func cost(of media: Media, detail: ImageDetail, maxImageBudget: Int?) -> Cost {
        guard case .image(let source) = media else { return Cost(preparing: 8 << 20, inputs: 2 << 20) }
        let (width, height) = source.pixelSize() ?? (4096, 4096)
        let tokens = detail.tokens(width: width, height: height, maxBudget: maxImageBudget)
        let target = VisionInputs.targetSize(height: height, width: width, tokens: tokens)
        let patches = tokens * 9
        return Cost(
            preparing: width * height * 4 + target.width * height * 3 + target.width * target.height * 3,
            inputs: patches * 768 * 2 * 2 + patches * 64 * 2 * 2 + tokens * patches * 2 + patches * 2)
    }

    static func prepare(_ source: ImageInput, detail: ImageDetail, maxBudget: Int? = nil, assets: VisionAssets) throws -> VisionInputs {
        let image = try source.decode()
        let tokens = detail.tokens(width: image.width, height: image.height, maxBudget: maxBudget)
        guard assets.budgets.contains(tokens) else {
            throw ImageDetail.budgets.contains(tokens)
                ? GemmbeddingsError.notInstalled("vision_\(tokens)")
                : GemmbeddingsError.invalidAsset("vision model has no \(tokens)-token budget")
        }
        return try VisionInputs(image: try RGBImage(image), tokens: tokens, table: assets.positions)
    }

    static func prepare(_ clip: AudioInput, truncation: Truncation = .toInstalledSize, assets: AudioAssets) throws -> AudioInputs {
        if truncation == .none, clip.exceeds(frames: assets.frames) {
            throw GemmbeddingsError.tooLong(limit: AudioFeatures.tokens(frames: assets.frames))
        }
        return try AudioInputs(samples: try clip.decode(), frames: assets.frames, filters: assets.filters)
    }

    static func encodeAudio(_ model: MLModel, _ inputs: AudioInputs) async throws -> SoftTokens {
        let output = try await model.prediction(from: inputs.provider)
        guard let array = output.featureValue(for: "soft_tokens")?.multiArrayValue,
              array.shape.count == 4, array.shape[3].intValue == inputs.budget
        else { throw GemmbeddingsError.predictionFailed("audio model returned no soft tokens") }
        return SoftTokens(array: array, count: inputs.tokens, channelAxis: 1, tokenAxis: 3)
    }

    static func vision(_ model: MLModel, _ inputs: VisionInputs) async throws -> SoftTokens {
        let output = try await model.prediction(from: inputs.provider)
        guard let array = output.featureValue(for: "soft_tokens")?.multiArrayValue,
              array.shape.count == 4, array.shape[3].intValue == inputs.budget
        else { throw GemmbeddingsError.predictionFailed("vision model returned no soft tokens") }
        return SoftTokens(array: array, count: inputs.tokens, channelAxis: 1, tokenAxis: 3)
    }
}
