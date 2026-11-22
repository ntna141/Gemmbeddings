import Foundation
import Testing
@testable import Gemmbeddings

let modelDirectory = ProcessInfo.processInfo.environment["GEMMBEDDINGS_MODEL_DIR"].map { URL(fileURLWithPath: $0) }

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

@available(iOS 18, macOS 15, *)
actor Shared {
    static let shared = Shared()
    private var embedder: Embedder?

    func full() async throws -> Embedder {
        if let embedder { return embedder }
        let loaded = try await Embedder.load(from: modelDirectory!, dimensions: .d768)
        embedder = loaded
        return loaded
    }
}

@Suite(.enabled(if: modelDirectory != nil, "set GEMMBEDDINGS_MODEL_DIR"), .serialized)
struct ModelTests {
    @Test func tokenizerMatchesReference() throws {
        let tokenizer = try GemmaTokenizer(tokenizerJsonURL: modelDirectory!.appendingPathComponent("tokenizer.json"))
        for fixture in try loadFixtures() {
            let ids = tokenizer.encode(fixture.prompt.apply(to: fixture.text), maxLength: .max)
            #expect(ids == fixture.ids, "\(fixture.text.prefix(40))")
        }
    }

    @available(iOS 18, macOS 15, *)
    @Test func singleEmbeddingsMatchReference() async throws {
        let embedder = try await Shared.shared.full()
        var lowest: Float = 1
        for fixture in try loadFixtures() {
            guard let reference = fixture.embedding else { continue }
            let vector = try await embedder.embed(fixture.text, prompt: fixture.prompt)
            let similarity = cosine(vector, reference)
            lowest = min(lowest, similarity)
            #expect(similarity >= 0.998, "\(fixture.text.prefix(40)): cosine \(similarity)")
        }
        print("single: lowest cosine to sentence-transformers fp32 = \(lowest)")
        let clock = ContinuousClock()
        _ = try await embedder.embed(query: "dentist invoice")
        let elapsed = try await clock.measure {
            for _ in 0..<50 { _ = try await embedder.embed(query: "dentist invoice") }
        }
        print("query latency through Embedder (shortest function, warm): \(elapsed / 50)")
    }

    @available(iOS 18, macOS 15, *)
    @Test func packedEmbeddingsMatchReference() async throws {
        let embedder = try await Shared.shared.full()
        let fixtures = try loadFixtures().filter { $0.embedding != nil }
        let vectors = try await embedder.embed(fixtures.map { ($0.text, $0.prompt) })
        for (fixture, vector) in zip(fixtures, vectors) {
            let similarity = cosine(vector, fixture.embedding!)
            #expect(similarity >= 0.998, "\(fixture.text.prefix(40)): cosine \(similarity)")
        }
        print("packed: lowest cosine = \(zip(fixtures, vectors).map { cosine($1, $0.embedding!) }.min()!)")
    }

    @available(iOS 18, macOS 15, *)
    @Test func longTextIsTruncated() async throws {
        let embedder = try await Shared.shared.full()
        let long = try #require(try loadFixtures().first { $0.ids.count > 512 })
        let ids = embedder.tokenizer.encode(long.prompt.apply(to: long.text), maxLength: embedder.maxTokens)
        #expect(ids.count == 512)
        #expect(ids.last == embedder.tokenizer.eosId)
        #expect(try await embedder.embed(long.text, prompt: long.prompt).count == 768)
    }

    @available(iOS 18, macOS 15, *)
    @Test func queryFindsItsDocument() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!, dimensions: .d512)
        let documents = [
            "The northern lights are caused by charged particles from the sun.",
            "Invoice from Bright Smile Dental: cleaning and x-rays, $240, due March 3.",
            "milk, eggs, sourdough bread, spinach",
        ]
        let vectors = try await embedder.embed(documents, prompt: .document(title: nil))
        #expect(vectors.allSatisfy { $0.count == 512 })
        for (query, expected) in [("dentist bill", 1), ("aurora borealis", 0), ("what to buy at the store", 2)] {
            let q = try await embedder.embed(query: query)
            let best = vectors.indices.max { cosine(q, vectors[$0]) < cosine(q, vectors[$1]) }
            #expect(best == expected, "\(query)")
        }
    }

    @available(iOS 18, macOS 15, *)
    @Test func installVerifiesTheFolder() async throws {
        try await ModelStore.install(from: modelDirectory!)
        #expect(ModelStore.isInstalled(in: modelDirectory!))
    }

    @available(iOS 18, macOS 15, *)
    @Test func loadsOnlyTheFunctionsItNeedsAndCapsThem() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!, maxLoadedFunctions: 1)
        #expect(embedder.loadedFunctions.isEmpty)
        _ = try await embedder.embed(query: "dentist invoice")
        #expect(embedder.loadedFunctions == [embedder.functions[0].name])
        _ = try await embedder.embed(document: String(repeating: "invoice line item ", count: 60))
        #expect(embedder.loadedFunctions == [embedder.functions.last!.name])
        embedder.unload()
        #expect(embedder.loadedFunctions.isEmpty)
    }

    @available(iOS 18, macOS 15, *)
    @Test func packedCallsMatchSingleCalls() async throws {
        let embedder = try await Shared.shared.full()
        let texts = (0..<9).map { "note \($0): pick up the dry cleaning and call the dentist about the invoice" }
        let packed = try await embedder.embed(texts, prompt: .document(title: nil))
        for (text, vector) in zip(texts, packed) {
            let single = try await embedder.embed(document: text)
            #expect(cosine(single, vector) >= 0.9995)
        }
    }
}

let downloadURL = ProcessInfo.processInfo.environment["GEMMBEDDINGS_DOWNLOAD_URL"].flatMap(URL.init(string:))

@Suite(.enabled(if: downloadURL != nil, "set GEMMBEDDINGS_DOWNLOAD_URL"))
struct DownloadTests {
    @available(iOS 18, macOS 15, *)
    @Test func downloadsTheHostedModel() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await ModelStore.download(from: downloadURL!, to: directory)
        #expect(ModelStore.isInstalled(in: directory))

        let embedder = try await Embedder.load(from: directory, dimensions: .d768)
        for fixture in try loadFixtures() {
            guard let reference = fixture.embedding else { continue }
            let vector = try await embedder.embed(fixture.text, prompt: fixture.prompt)
            #expect(cosine(vector, reference) >= 0.998, "\(fixture.text.prefix(40))")
        }
    }
}
