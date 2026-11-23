import AVFoundation
import Foundation
import Testing
@testable import Gemmbeddings

struct AudioFixture: Decodable {
    let audio: String
    let tokens: Int?
    let text: String?
    let embedding: [Float]
}

func loadAudioFixtures() throws -> [AudioFixture] {
    let url = try #require(Bundle.module.url(forResource: "Fixtures/audio", withExtension: "json"))
    return try JSONDecoder().decode([AudioFixture].self, from: Data(contentsOf: url))
}

func fixtureAudioURL(_ name: String) throws -> URL {
    try #require(Bundle.module.url(forResource: "Fixtures/audio/\(name)", withExtension: nil))
}

@Suite(.enabled(if: modelDirectory != nil, "set GEMMBEDDINGS_MODEL_DIR"), .serialized)
struct AudioTests {
    @Test func logMelMatchesReference() async throws {
        let embedder = try await VisionShared.shared.full()
        let assets = try await embedder.audioAssets()
        let samples = try AudioInput.file(try fixtureAudioURL("weather.wav")).decode()
        let (values, frames) = AudioFeatures.logMel(samples, filters: assets.filters)
        let reference = try Data(contentsOf: try fixtureAudioURL("weather.mel.f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        #expect(frames * 128 == reference.count)
        let worst = zip(values, reference).map { abs($0 - $1) }.max() ?? .infinity
        print("log-mel: \(frames) frames, largest difference from Google's extractor \(worst)")
        #expect(worst < 1e-3)
    }

    @Test func clipsMatchReference() async throws {
        let embedder = try await VisionShared.shared.full()
        var worst: Float = 1
        for fixture in try loadAudioFixtures() {
            let url = try fixtureAudioURL(fixture.audio)
            let input: Input = if let text = fixture.text {
                Input(text.components(separatedBy: "<|audio|>").enumerated().flatMap { index, piece -> [Part] in
                    index == 0 ? [.text(piece)] : [.audioFile(url), .text(piece)]
                }.filter { if case .text(let t) = $0 { !t.isEmpty } else { true } })
            } else {
                .audio(url)
            }
            let similarity = cosine(try await embedder.embed(input), fixture.embedding)
            worst = min(worst, similarity)
            print("\(fixture.audio)\(fixture.text == nil ? "" : " + text"): cosine \(similarity)")
            #expect(similarity >= 0.998, "\(fixture.audio)")
            if let tokens = fixture.tokens {
                #expect(try await embedder.tokenCount(of: .audio(url)) == tokens + 4)
            }
        }
        print("worst audio cosine against fp32: \(worst)")
    }

    @Test func resampledAndRawInputsMatch() async throws {
        let embedder = try await VisionShared.shared.full()
        let original = try await embedder.embed(.audio(try fixtureAudioURL("weather.wav")))
        let stereo = try await embedder.embed(.audio(try fixtureAudioURL("weather-22k-stereo.wav")))
        print("22.05 kHz stereo file vs 16 kHz mono original: cosine \(cosine(stereo, original))")
        #expect(cosine(stereo, original) >= 0.995)
        let samples = try AudioInput.file(try fixtureAudioURL("weather.wav")).decode()
        #expect(try await embedder.embed(.audio(samples: samples, sampleRate: 16_000)) == original)
    }

    @Test func audioLoadsOnlyWhenAsked() async throws {
        try await ModelStore.install(.audio, from: modelDirectory!)
        let embedder = try await Embedder.load(from: modelDirectory!)
        let url = try fixtureAudioURL("weather.wav")
        await #expect(throws: GemmbeddingsError.notLoaded("audio")) { try await embedder.embed(.audio(url)) }
        try await embedder.load(.audio)
        #expect(embedder.isLoaded(.audio))
        _ = try await embedder.embed(.audio(url))
        embedder.unload(.audio)
        #expect(!embedder.isLoaded(.audio))
        #expect(embedder.loadedFunctions.isEmpty)
    }

    @Test func audioTiming() async throws {
        let embedder = try await VisionShared.shared.full()
        let twelve = try AudioInput.file(try fixtureAudioURL("twelve.wav")).decode()
        let thirty = Array((twelve + twelve + twelve).prefix(480_000))
        for (name, samples) in [("12 s", twelve), ("30 s", thirty)] {
            _ = try await embedder.embed(.audio(samples: samples, sampleRate: 16_000))
            var times: [Double] = []
            for _ in 0..<5 {
                let start = Date()
                _ = try await embedder.embed(.audio(samples: samples, sampleRate: 16_000))
                times.append(Date().timeIntervalSince(start) * 1000)
            }
            print("audio \(name): median \(times.sorted()[2]) ms")
        }
        let urls = Array(repeating: try fixtureAudioURL("dentist.wav"), count: 6)
        let start = Date()
        _ = try await embedder.embeddings(urls.map { .audio($0) }).vectors()
        print("6 × 6 s files as a batch: \(Date().timeIntervalSince(start) * 1000) ms")
    }
}
