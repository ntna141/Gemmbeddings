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

actor Shared {
    static let shared = Shared()
    private var embedder: Embedder?

    func full() async throws -> Embedder {
        if let embedder { return embedder }
        let loaded = try await Embedder.load(from: modelDirectory!, dimensions: .d768)
        try await loaded.load()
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
        let embedder = try await Embedder.load(from: modelDirectory!, dimensions: .d512)
        try await embedder.load()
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
        let package = modelDirectory!.appendingPathComponent("GemmbeddingsText.mlpackage")
        #expect(!FileManager.default.fileExists(atPath: package.path))
    }

    @Test func loadsOnlyWhatTheAppAsksFor() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!)
        let (short, long) = (embedder.functions[0].name, embedder.functions.last!.name)
        #expect(embedder.loadedFunctions.isEmpty)
        await #expect(throws: GemmbeddingsError.notLoaded(short)) { try await embedder.embed(.query("dentist invoice")) }

        try await embedder.load([short])
        #expect(embedder.loadedFunctions == [short])
        let query = try await embedder.embed(.query("dentist invoice"))
        let document = String(repeating: "invoice line item ", count: 400)
        await #expect(throws: GemmbeddingsError.notLoaded(long)) { try await embedder.embed(.document(document)) }
        #expect(embedder.loadedFunctions == [short])

        try await embedder.load([long])
        embedder.unload([short])
        #expect(embedder.loadedFunctions == [long])
        #expect(cosine(try await embedder.embed(.query("dentist invoice")), query) >= 0.9995)
        _ = try await embedder.embed(.document(document))

        embedder.unload()
        #expect(embedder.loadedFunctions.isEmpty)
    }

    @Test func longQueriesAreCutToTheLoadedSize() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!)
        let short = "receipt from the dentist in march"
        let long = String(repeating: "find the note where I wrote down the wifi password for the cabin ", count: 10)
        await #expect(throws: GemmbeddingsError.notLoaded(embedder.functions[0].name)) { try await embedder.willTruncate(.query(short)) }
        try await embedder.load(.queries)
        #expect(try await embedder.willTruncate(.query(short)) == false)
        #expect(try await embedder.willTruncate(.query(long)))
        let vector = try await embedder.embed(.query(long))
        #expect(vector.count == embedder.dimensions.rawValue)
        try await embedder.load(.documents)
        #expect(try await embedder.willTruncate(.query(long)) == false)
        #expect(cosine(try await embedder.embed(.query(long)), vector) < 0.9999)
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

@Suite(.enabled(if: downloadURL != nil, "set GEMMBEDDINGS_DOWNLOAD_URL"))
struct DownloadTests {
    @Test func downloadsTheHostedModel() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await ModelStore.download(from: downloadURL!, to: directory)
        #expect(ModelStore.isInstalled(in: directory))
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("GemmbeddingsText.mlpackage").path))
        try await ModelStore.download(from: downloadURL!, to: directory)

        let embedder = try await Embedder.load(from: directory, dimensions: .d768)
        try await embedder.load()
        for fixture in try loadFixtures() {
            guard let reference = fixture.embedding else { continue }
            let vector = try await embedder.embed(.text(fixture.text, prompt: fixture.prompt))
            #expect(cosine(vector, reference) >= 0.998, "\(fixture.text.prefix(40))")
        }
    }
}
