import Foundation
import Synchronization
import Testing
@testable import Gemmbeddings

let modelDirectory = ProcessInfo.processInfo.environment["GEMMBEDDINGS_MODEL_DIR"].map { URL(fileURLWithPath: $0) }

@Test func onlyDefaultSetupUpgradesSupersededModels() throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? manager.removeItem(at: root) }
    func install(_ folder: URL, _ package: String, _ digest: String, format: Int = 1) throws {
        let compiled = folder.appendingPathComponent(package + ".mlmodelc")
        try manager.createDirectory(at: compiled, withIntermediateDirectories: true)
        let manifest = """
        {"format":\(format),"functions":[{"name":"embed_512","tokens":512,"slots":1}],
         "files":[{"path":"\(package).mlpackage/Data/com.apple.CoreML/weights/weight.bin","size":1,"sha256":"\(digest)"}]}
        """
        try Data(manifest.utf8).write(to: folder.appendingPathComponent("manifest.json"))
        try Data(digest.utf8).write(to: compiled.appendingPathComponent("gemmbeddings-manifest"))
        try Data().write(to: folder.appendingPathComponent(".gemmbeddings-verified"))
    }
    func installVisionV2(_ folder: URL, installed: [Int], digest: String) throws {
        try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data([0]).write(to: folder.appendingPathComponent("weight.bin"))
        var functions: [[String: Any]] = []
        var files: [[String: Any]] = [["path": "weight.bin", "size": 1, "sha256": digest]]
        for b in ImageDetail.budgets {
            let name = "vision_\(b)"
            let pkg = "GemmbeddingsVision.\(name)"
            let specHash = "spec-\(b)"
            functions.append(["name": name, "tokens": b, "slots": 1, "patches": b * 9])
            files.append(["path": "\(pkg).mlpackage/model.mlmodel", "size": 1, "sha256": specHash])
            if installed.contains(b) {
                let compiled = folder.appendingPathComponent(pkg + ".mlmodelc")
                try manager.createDirectory(at: compiled, withIntermediateDirectories: true)
                let stamp = [digest, specHash].sorted().joined(separator: ",")
                try Data(stamp.utf8).write(to: compiled.appendingPathComponent("gemmbeddings-manifest"))
            }
        }
        let manifest: [String: Any] = ["format": 2, "functions": functions, "budgets": ImageDetail.budgets, "positionRows": 3360, "files": files]
        try JSONSerialization.data(withJSONObject: manifest).write(to: folder.appendingPathComponent("manifest.json"))
        try Data().write(to: folder.appendingPathComponent(".gemmbeddings-verified"))
    }
    let vision = root.appendingPathComponent("vision")
    try install(root, "GemmbeddingsText.embed_512", "6006672004e1ea3852b5459a03b45743ecf2eb415e0e2f3af3cdac013a707d8c", format: 2)
    try install(vision, "GemmbeddingsVision", "36369fd40ead4f5bf1c24f0e10ebdc91c6c6e58e9886f0f42196c0c7e9dd6be5", format: 1)
    let record = ProcessInfo.processInfo.operatingSystemVersionString + "\nembed_512\nvision"
    try Data(record.utf8).write(to: root.appendingPathComponent(".gemmbeddings-prepared"))
    let uses: [Capability] = [.imagesUpTo(.standard)]
    let custom = URL(fileURLWithPath: "/custom")
    #expect(!ModelStore.isInstalled(uses, in: root))
    #expect(ModelStore.isInstalled([.queries], in: root))
    #expect(!ModelStore.isReady([.queries], in: root))
    #expect(ModelStore.isReady([.queries], in: root, from: custom))
    #expect(!ModelStore.isReady(uses, in: root))
    #expect(!ModelStore.isReady(uses, in: root, from: custom))

    try install(root, "GemmbeddingsText.embed_512", "new-text-weights", format: 2)
    #expect(ModelStore.isReady([.queries], in: root))
    #expect(!ModelStore.isReady(uses, in: root))

    try manager.removeItem(at: vision)
    try installVisionV2(vision, installed: [70, 140, 280], digest: "ane-vision-weights")
    let v2Record = ProcessInfo.processInfo.operatingSystemVersionString + "\nembed_512\nvision_70\nvision_140\nvision_280"
    try Data(v2Record.utf8).write(to: root.appendingPathComponent(".gemmbeddings-prepared"))
    #expect(ModelStore.isInstalled(uses, in: root))
    #expect(ModelStore.isReady(uses, in: root))
    #expect(!ModelStore.isReady([.images], in: root))
}

struct Fixture: Decodable {
    let kind: String
    let title: String?
    let text: String
    let ids: [Int32]
    let embedding: [Float]?

    var prompt: Prompt {
        switch kind {
        case "searchQuery": .searchQuery
        case "codeRetrieval": .codeRetrieval
        case "document": .document(title: title)
        default: .none
        }
    }
}

func loadFixtures() throws -> [Fixture] {
    let url = try #require(Bundle.module.url(forResource: "Fixtures/reference", withExtension: "json"))
    return try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
}

func cosine(_ a: [Float], _ b: [Float]) -> Float {
    let dot = zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
    let na = a.reduce(0) { $0 + $1 * $1 }.squareRoot()
    let nb = b.reduce(0) { $0 + $1 * $1 }.squareRoot()
    return dot / (na * nb)
}

actor Shared {
    static let shared = Shared()
    private var embedder: Embedder?

    func full() async throws -> Embedder {
        if let embedder { return embedder }
        let loaded = try await Embedder.load(from: modelDirectory!, configuration: .init(dimensions: .d768))
        try await loaded.load(.documents)
        embedder = loaded
        return loaded
    }
}

@Suite(.enabled(if: modelDirectory != nil, "set GEMMBEDDINGS_MODEL_DIR"), .serialized)
struct ModelTests {
    @Test func tokenizerMatchesReference() throws {
        let tokenizer = try GemmaTokenizer(url: modelDirectory!.appendingPathComponent(ModelStore.tokenizerFile))
        for fixture in try loadFixtures() {
            let ids = tokenizer.encode(fixture.prompt.apply(to: fixture.text), maxLength: .max)
            #expect(ids == fixture.ids, "\(fixture.text.prefix(40))")
        }
    }

    @Test func eachSizeIsCompiledOnItsOwnAndSharesOneWeightsFile() async throws {
        let directory = modelDirectory!
        try await ModelStore.install(from: directory)
        #expect(ModelStore.isInstalled(in: directory))
        func fileNumber(_ url: URL) throws -> Int? {
            try FileManager.default.attributesOfItem(atPath: url.path)[.systemFileNumber] as? Int
        }
        let weights = try #require(try fileNumber(directory.appendingPathComponent(ModelStore.weightsFile)))
        let embedder = try await Embedder.load(from: directory)
        #expect(embedder.functionNames.count == 8)
        for name in embedder.functionNames {
            let compiled = ModelStore.compiledURL(size: name, in: directory)
            let program = try String(contentsOf: compiled.appendingPathComponent("model.mil"), encoding: .utf8)
            #expect(program.components(separatedBy: "\n    func ").count == 2, "\(name)")
            #expect(try fileNumber(compiled.appendingPathComponent("weights/weight.bin")) == weights, "\(name)")
            #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent(ModelStore.package(size: name)).path))
        }
    }

    @Test func documentsCanLoadJustTheSizeTheyNeed() async throws {
        for (tokens, expected) in [(64, 64), (65, 80), (500, 512), (5000, 1152)] {
            let embedder = try await Embedder.load(from: modelDirectory!)
            try await embedder.load(.documentsUpTo(tokens))
            #expect(await embedder.loadedResources == [.text(tokens: expected)])
        }
    }

    @Test func setUpPreparesWhatIsNamedAndIsRedoneAfterASystemUpdate() async throws {
        let copy = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: copy) }
        try FileManager.default.copyItem(at: modelDirectory!, to: copy)
        let record = copy.appendingPathComponent(".gemmbeddings-prepared")
        try? FileManager.default.removeItem(at: record)
        let nowhere = URL(fileURLWithPath: "/nonexistent")
        let uses: [Capability] = [.queries, .documentsUpTo(500)]
        #expect(ModelStore.isInstalled(uses, in: copy))
        #expect(!ModelStore.isReady(uses, in: copy))

        let steps = Mutex<[ModelStore.SetupStep]>([])
        try await ModelStore.prepare(uses, from: nowhere, to: copy) { step in steps.withLock { $0.append(step) } }
        #expect(steps.withLock { $0 } == [.preparing])
        #expect(try String(contentsOf: record, encoding: .utf8).split(separator: "\n").dropFirst() == ["embed_512", "embed_64"])
        #expect(ModelStore.isReady(uses, in: copy))
        #expect(ModelStore.isReady([.queries], in: copy))
        #expect(!ModelStore.isReady([.documents], in: copy))
        #expect(!ModelStore.isReady([.queries, .audio], in: copy))

        try await ModelStore.prepare([.documentsUpTo(70)], from: nowhere, to: copy)
        #expect(ModelStore.isReady(uses + [.documentsUpTo(70)], in: copy))

        let current = try String(contentsOf: record, encoding: .utf8)
        try current.replacingOccurrences(of: ProcessInfo.processInfo.operatingSystemVersionString, with: "an older system")
            .write(to: record, atomically: true, encoding: .utf8)
        #expect(!ModelStore.isReady(uses, in: copy))
        try await ModelStore.prepare(uses, from: nowhere, to: copy)
        #expect(ModelStore.isReady(uses, in: copy))
        #expect(!ModelStore.isReady([.documentsUpTo(70)], in: copy))
    }

    @Test func singleEmbeddingsMatchReference() async throws {
        let embedder = try await Shared.shared.full()
        var lowest: Float = 1
        for fixture in try loadFixtures() {
            guard let reference = fixture.embedding else { continue }
            let vector = try await embedder.embed(.text(fixture.text, prompt: fixture.prompt))
            let similarity = cosine(vector, reference)
            lowest = min(lowest, similarity)
            #expect(similarity >= 0.998, "\(fixture.text.prefix(40)): cosine \(similarity)")
        }
        print("single: lowest cosine to sentence-transformers fp32 = \(lowest)")
        let clock = ContinuousClock()
        _ = try await embedder.embed(.query("dentist invoice"))
        let elapsed = try await clock.measure {
            for _ in 0..<50 { _ = try await embedder.embed(.query("dentist invoice")) }
        }
        print("query latency through Embedder (shortest function, warm): \(elapsed / 50)")
    }

    @Test func packedEmbeddingsMatchReference() async throws {
        let embedder = try await Shared.shared.full()
        let fixtures = try loadFixtures().filter { $0.embedding != nil }
        let vectors = try await embedder.embeddings(fixtures.map { Input([.text($0.text)], prompt: $0.prompt) }).vectors()
        for (fixture, vector) in zip(fixtures, vectors) {
            let similarity = cosine(vector, fixture.embedding!)
            #expect(similarity >= 0.998, "\(fixture.text.prefix(40)): cosine \(similarity)")
        }
        print("packed: lowest cosine = \(zip(fixtures, vectors).map { cosine($1, $0.embedding!) }.min()!)")
    }

    @Test func longTextIsTruncated() async throws {
        let embedder = try await Shared.shared.full()
        let long = String(repeating: "the sync engine merges every field ", count: 400)
        let ids = embedder.tokenizer.encode(Prompt.document(title: nil).apply(to: long), maxLength: embedder.maxTokens)
        #expect(ids.count == embedder.maxTokens)
        #expect(ids.last == embedder.tokenizer.eosId)
        #expect(try await embedder.embed(.document(long)).count == 768)
    }

    @Test func queryFindsItsDocument() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!, configuration: .init(dimensions: .d512))
        try await embedder.load(.documents)
        let documents = [
            "The northern lights are caused by charged particles from the sun.",
            "Invoice from Bright Smile Dental: cleaning and x-rays, $240, due March 3.",
            "milk, eggs, sourdough bread, spinach",
        ]
        let vectors = try await embedder.embeddings(documents.map { .text($0, prompt: .document(title: nil)) }).vectors()
        #expect(vectors.allSatisfy { $0.count == 512 })
        for (query, expected) in [("dentist bill", 1), ("aurora borealis", 0), ("what to buy at the store", 2)] {
            let q = try await embedder.embed(.query(query))
            let best = vectors.indices.max { cosine(q, vectors[$0]) < cosine(q, vectors[$1]) }
            #expect(best == expected, "\(query)")
        }
    }

    @Test func installVerifiesTheFolder() async throws {
        try await ModelStore.install(from: modelDirectory!)
        #expect(ModelStore.isInstalled(in: modelDirectory!))
        #expect(try FileManager.default.contentsOfDirectory(atPath: modelDirectory!.path).filter { $0.hasSuffix(".mlpackage") }.isEmpty)
    }

    @Test func installRefusesADamagedFile() async throws {
        try await ModelStore.install(from: modelDirectory!)
        let copy = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: copy) }
        try FileManager.default.copyItem(at: modelDirectory!, to: copy)
        try FileManager.default.removeItem(at: copy.appendingPathComponent(".gemmbeddings-verified"))
        let tokenizer = copy.appendingPathComponent(ModelStore.tokenizerFile)
        var bytes = try Data(contentsOf: tokenizer)
        bytes[bytes.count / 2] ^= 0xFF
        try bytes.write(to: tokenizer, options: .atomic)

        await #expect(throws: GemmbeddingsError.self) { try await ModelStore.install(from: copy) }
        #expect(!ModelStore.isInstalled(in: copy))
    }

    @Test func loadsOnDemandAndCanBeUnloaded() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!)
        let short = Embedder.Resource.text(tokens: embedder.functions[0].tokens)
        let long = Embedder.Resource.text(tokens: embedder.functions.last!.tokens)
        #expect(await embedder.loadedResources.isEmpty)

        let query = try await embedder.embed(.query("dentist invoice"))
        #expect(await embedder.loadedResources == [short])

        let document = String(repeating: "invoice line item ", count: 400)
        _ = try await embedder.embed(.document(document))
        #expect(await embedder.loadedResources.contains(long))

        await embedder.unload(resources: [short])
        #expect(await !embedder.loadedResources.contains(short))
        #expect(cosine(try await embedder.embed(.query("dentist invoice")), query) >= 0.9995)

        await embedder.unload()
        #expect(await embedder.loadedResources.isEmpty)
    }

    @Test func longQueriesAreCutToAvailableSize() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!)
        let short = "receipt from the dentist in march"
        let huge = String(repeating: "find the note where I wrote down the wifi password for the cabin ", count: 250)
        #expect(try await embedder.willTruncate(.query(short)) == false)
        #expect(try await embedder.willTruncate(.query(huge)))
        let vector = try await embedder.embed(.query(huge))
        #expect(vector.count == embedder.dimensions.rawValue)
    }

    @Test func boundedTokenizingMatchesFullTokenizing() async throws {
        let embedder = try await Shared.shared.full()
        let tokenizer = embedder.tokenizer
        let pieces = ["The sync engine merges every field by keeping the newest version. ", "東京の天気は晴れです。",
                      " 🧾💸 ", " தெரிவித்துள்ளது ", "────────────────", "…………………………", "naïve café ", "\n\n  ", "x"]
        var texts = try loadFixtures().map(\.text)
        for seed in 0..<6 {
            var text = ""
            var state = UInt64(seed + 1)
            while text.utf8.count < 400_000 {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                text += pieces[Int(state >> 33) % pieces.count]
            }
            texts.append(text)
        }
        for text in texts {
            let full = tokenizer.tokenize(text)
            for limit in [64, 80, 512, 1152] {
                #expect(tokenizer.encode(text, maxLength: limit) == [tokenizer.bosId] + full.prefix(limit - 2) + [tokenizer.eosId],
                        "limit \(limit), \(text.prefix(30))")
            }
        }
    }

    @Test func hugeQueriesStayFast() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!)
        try await embedder.load(.queries)
        let huge = String(repeating: "find the note where I wrote down the wifi password for the cabin ", count: 80_000)
        var start = Date()
        #expect(try await embedder.willTruncate(.query(huge)))
        let check = Date().timeIntervalSince(start) * 1000
        start = Date()
        _ = try await embedder.embed(.query(huge))
        let embed = Date().timeIntervalSince(start) * 1000
        print("\(huge.utf8.count / 1_000_000) MB query: willTruncate \(check) ms, embed \(embed) ms")
        #expect(check < 50)
        #expect(embed < 200)
    }

    @Test func packedCallsMatchSingleCalls() async throws {
        let embedder = try await Shared.shared.full()
        let texts = (0..<9).map { "note \($0): pick up the dry cleaning and call the dentist about the invoice" }
        let packed = try await embedder.embeddings(texts.map { .text($0, prompt: .document(title: nil)) }).vectors()
        for (text, vector) in zip(texts, packed) {
            let single = try await embedder.embed(.document(text))
            #expect(cosine(single, vector) >= 0.9995)
        }
    }
}

let downloadURL = ProcessInfo.processInfo.environment["GEMMBEDDINGS_DOWNLOAD_URL"].flatMap(URL.init(string:))

@Suite(.enabled(if: downloadURL != nil, "set GEMMBEDDINGS_DOWNLOAD_URL"), .serialized)
struct DownloadTests {
    @Test func downloadsTheHostedModel() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await ModelStore.download(from: downloadURL!, to: directory)
        #expect(ModelStore.isInstalled(in: directory))
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).filter { $0.hasSuffix(".mlpackage") }.isEmpty)
        try await ModelStore.download(from: downloadURL!, to: directory)

        let embedder = try await Embedder.load(from: directory, configuration: .init(dimensions: .d768))
        try await embedder.load(.documents)
        for fixture in try loadFixtures() {
            guard let reference = fixture.embedding else { continue }
            let vector = try await embedder.embed(.text(fixture.text, prompt: fixture.prompt))
            #expect(cosine(vector, reference) >= 0.998, "\(fixture.text.prefix(40))")
        }
    }

    @Test func setUpDownloadsOnlyWhatIsNamed() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let uses: [Capability] = [.queries, .documentsUpTo(500)]
        #expect(!ModelStore.isInstalled(uses, in: directory))
        #expect(!ModelStore.isReady(uses, in: directory))

        let steps = Mutex<[ModelStore.SetupStep]>([])
        try await ModelStore.prepare(uses, from: downloadURL!, to: directory) { step in steps.withLock { $0.append(step) } }
        let seen = steps.withLock { $0 }
        #expect(seen.last == .preparing)
        #expect(seen.dropLast().last?.fraction == 1)
        #expect(ModelStore.isInstalled(uses, in: directory))
        #expect(ModelStore.isReady(uses, in: directory))
        #expect(!ModelStore.isInstalled(.text, in: directory))
        let compiled = try FileManager.default.contentsOfDirectory(atPath: directory.path).filter { $0.hasSuffix(".mlmodelc") }.sorted()
        #expect(compiled == ["GemmbeddingsText.embed_512.mlmodelc", "GemmbeddingsText.embed_64.mlmodelc"])

        let embedder = try await Embedder.load(from: directory)
        #expect(embedder.installedResources == [.text(tokens: 64), .text(tokens: 512)])
        try await embedder.load(.queries)
        #expect(try await embedder.embed(.query("anything")).count == 512)
        await #expect(throws: GemmbeddingsError.notInstalled("embed_80")) {
            try await embedder.load(resources: [.text(tokens: 80)])
        }

        let more = uses + [.documentsUpTo(70)]
        #expect(!ModelStore.isReady(more, in: directory))
        try await ModelStore.prepare(more, from: downloadURL!, to: directory)
        #expect(ModelStore.isReady(more, in: directory))
        #expect(FileManager.default.fileExists(atPath: ModelStore.compiledURL(size: "embed_80", in: directory).path))
        let ready = try await Embedder.load(for: more, from: URL(fileURLWithPath: "/nonexistent"), in: directory)
        #expect(try await ready.embed(.query("anything")).count == 512)
    }
}
