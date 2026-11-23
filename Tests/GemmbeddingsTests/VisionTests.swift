import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import Gemmbeddings

struct VisionFixture: Decodable {
    let image: String
    let detail: String
    let text: String?
    let embedding: [Float]

    var imageDetail: ImageDetail {
        switch detail {
        case "low": .low
        case "medium": .medium
        case "high": .high
        case "maximum": .maximum
        default: .standard
        }
    }
}

func loadVisionFixtures() throws -> [VisionFixture] {
    let url = try #require(Bundle.module.url(forResource: "Fixtures/vision", withExtension: "json"))
    return try JSONDecoder().decode([VisionFixture].self, from: Data(contentsOf: url))
}

func fixtureImageURL(_ name: String) throws -> URL {
    try #require(Bundle.module.url(forResource: "Fixtures/images/\(name)", withExtension: nil))
}

actor VisionShared {
    static let shared = VisionShared()
    private var embedder: Embedder?

    func full() async throws -> Embedder {
        if let embedder { return embedder }
        try await ModelStore.install(.vision, from: modelDirectory!)
        try await ModelStore.install(.audio, from: modelDirectory!)
        let loaded = try await Embedder.load(from: modelDirectory!, dimensions: .d768)
        try await loaded.load(.documents)
        try await loaded.load(.images)
        try await loaded.load(.audio)
        embedder = loaded
        return loaded
    }
}

@Test func directDecodeMatchesDrawing() throws {
    let photo = try ImageSource.image(at: try fixtureImageURL("photo.png"))
    var images: [(String, CGImage)] = []
    for name in ["photo.png", "invoice.png", "tall.png", "wide.png", "tiny.png"] {
        images.append((name, try ImageSource.image(at: try fixtureImageURL(name))))
    }
    let jpeg = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).jpg")
    defer { try? FileManager.default.removeItem(at: jpeg) }
    let destination = try #require(CGImageDestinationCreateWithURL(jpeg as CFURL, "public.jpeg" as CFString, 1, nil))
    CGImageDestinationAddImage(destination, photo, nil)
    #expect(CGImageDestinationFinalize(destination))
    images.append(("jpeg", try ImageSource.image(at: jpeg)))
    let bgra = try #require(CGContext(
        data: nil, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpace(name: CGColorSpace.sRGB)!,
        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGImageByteOrderInfo.order32Little.rawValue))
    bgra.draw(photo, in: CGRect(x: 0, y: 0, width: photo.width, height: photo.height))
    images.append(("bgra", try #require(bgra.makeImage())))
    for (name, image) in images {
        if name == "jpeg" || name == "bgra" { #expect(RGBImage.decoded(image) != nil, "\(name) should be read directly") }
        let target = VisionInputs.targetSize(height: image.height, width: image.width, tokens: 280)
        let direct = try RGBImage(image).resized(width: target.width, height: target.height)
        let drawn = try RGBImage(image, direct: false).resized(width: target.width, height: target.height)
        #expect(direct.data == drawn.data, "\(name)")
    }
}

@Suite(.enabled(if: modelDirectory != nil, "set GEMMBEDDINGS_MODEL_DIR"), .serialized)
struct VisionTests {
    @Test func imagesMatchReference() async throws {
        let embedder = try await VisionShared.shared.full()
        var worst: Float = 1
        for fixture in try loadVisionFixtures() where fixture.text == nil {
            let vector = try await embedder.embed(.image(try fixtureImageURL(fixture.image), detail: fixture.imageDetail))
            let similarity = cosine(vector, fixture.embedding)
            worst = min(worst, similarity)
            print("\(fixture.image) \(fixture.detail): cosine \(similarity)")
            #expect(similarity >= 0.998, "\(fixture.image) \(fixture.detail)")
        }
        print("worst image cosine against fp32: \(worst)")
    }

    @Test func mixedTextAndImageMatchesReference() async throws {
        let embedder = try await VisionShared.shared.full()
        let fixture = try #require(try loadVisionFixtures().first { $0.text != nil })
        let image = try ImageSource.image(at: try fixtureImageURL(fixture.image))
        let pieces = fixture.text!.components(separatedBy: "<|image|>")
        let vector = try await embedder.embed(Input([.text(pieces[0]), .image(image), .text(pieces[1])], detail: .standard))
        let similarity = cosine(vector, fixture.embedding)
        print("text + image: cosine \(similarity)")
        #expect(similarity >= 0.998)
    }

    @Test func textQueryFindsTheImage() async throws {
        let embedder = try await VisionShared.shared.full()
        let names = ["photo.png", "invoice.png", "tall.png", "wide.png"]
        var vectors: [[Float]] = []
        for name in names { vectors.append(try await embedder.embed(.image(try fixtureImageURL(name), detail: .standard))) }
        let query = try await embedder.embed(.query("dental invoice with the total due"))
        let best = vectors.indices.max { cosine(query, vectors[$0]) < cosine(query, vectors[$1]) }!
        #expect(names[best] == "invoice.png")
    }

    @Test func pdfPagesEmbedLikeTheirImages() async throws {
        let embedder = try await VisionShared.shared.full()
        let image = try ImageSource.image(at: try fixtureImageURL("invoice.png"))
        let pdf = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).pdf")
        defer { try? FileManager.default.removeItem(at: pdf) }
        var box = CGRect(x: 0, y: 0, width: 425, height: 550)
        let context = try #require(CGContext(pdf as CFURL, mediaBox: &box, nil))
        for _ in 0..<10 {
            context.beginPDFPage(nil)
            context.draw(image, in: box)
            context.endPDFPage()
        }
        context.closePDF()
        let count = try await embedder.pageCount(ofPDFAt: pdf)
        let pages = try await embedder.embeddings((0..<count).map { .pdfPage(pdf, page: $0) }).vectors()
        #expect(pages.count == 10)
        #expect(pages.allSatisfy { cosine($0, pages[0]) >= 0.9999 })
        let direct = try await embedder.embed(.image(image, detail: .maximum))
        print("pdf page vs image: cosine \(cosine(pages[0], direct))")
        #expect(cosine(pages[0], direct) >= 0.97)
    }

    @Test func imageTiming() async throws {
        let embedder = try await VisionShared.shared.full()
        let image = try ImageSource.image(at: try fixtureImageURL("photo.png"))
        for detail in ImageDetail.allCases where detail != .auto {
            _ = try await embedder.embed(.image(image, detail: detail))
            var times: [Double] = []
            for _ in 0..<5 {
                let start = Date()
                _ = try await embedder.embed(.image(image, detail: detail))
                times.append(Date().timeIntervalSince(start) * 1000)
            }
            print("image embedding \(detail) (\(detail.tokens!) tokens), warm: median \(times.sorted()[2]) ms")
        }
    }

    @Test func photoFilesKeepTheirOrientation() async throws {
        let embedder = try await VisionShared.shared.full()
        let source = try ImageSource.image(at: try fixtureImageURL("photo.png"))
        func render(width: Int, height: Int, rotated: Bool) throws -> CGImage {
            let context = try #require(CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.interpolationQuality = .high
            if rotated {
                context.translateBy(x: CGFloat(width), y: 0)
                context.rotate(by: .pi / 2)
                context.draw(source, in: CGRect(x: 0, y: 0, width: height, height: width))
            } else {
                context.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
            }
            return try #require(context.makeImage())
        }
        let upright = try render(width: 1200, height: 800, rotated: false)
        let stored = try render(width: 800, height: 1200, rotated: true)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, stored, [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
        let fromFile = try await embedder.embed(.image(url))
        let direct = try await embedder.embed(.image(upright))
        print("EXIF-rotated file vs upright image: cosine \(cosine(fromFile, direct))")
        #expect(cosine(fromFile, direct) >= 0.999)
    }

    @Test func cancellingStopsABatch() async throws {
        let embedder = try await VisionShared.shared.full()
        let image = try ImageSource.image(at: try fixtureImageURL("photo.png"))
        let start = Date()
        let task = Task { try await embedder.embeddings(Array(repeating: image, count: 24).map { .image($0, detail: .maximum) }).vectors() }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(Date().timeIntervalSince(start) < 5)
    }

    @MainActor @Test func imageWorkStaysOffTheMainThread() async throws {
        let embedder = try await VisionShared.shared.full()
        let source = try ImageSource.image(at: try fixtureImageURL("photo.png"))
        let context = try #require(CGContext(
            data: nil, width: 4032, height: 3024, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.draw(source, in: CGRect(x: 0, y: 0, width: 4032, height: 3024))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try #require(context.makeImage()), nil)
        #expect(CGImageDestinationFinalize(destination))
        _ = try await embedder.embed(.image(url))
        let ticker = Task { @MainActor in
            var worst: Double = 0
            var last = Date()
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 2_000_000)
                worst = max(worst, Date().timeIntervalSince(last) * 1000)
                last = Date()
            }
            return worst
        }
        _ = try await embedder.embed(.image(url))
        ticker.cancel()
        let worst = await ticker.value
        print("longest main-thread stall while embedding a 12 MP photo: \(worst) ms")
        #expect(worst < 50)
    }

    @Test func streamingGivesEveryItemAndMatchesSingleCalls() async throws {
        let embedder = try await VisionShared.shared.full()
        let urls = try ["photo.png", "invoice.png", "tiny.png", "wide.png"].map(fixtureImageURL)
        var seen: [Int: [Float]] = [:]
        for try await item in embedder.embeddings(urls.map { .image($0) }) { seen[item.index] = try item.result.get() }
        #expect(seen.keys.sorted() == Array(urls.indices))
        for (index, url) in urls.enumerated() {
            #expect(seen[index] == (try await embedder.embed(.image(url))), "\(url.lastPathComponent)")
        }
    }

    @Test func badFilesFailOnlyThemselves() async throws {
        let embedder = try await VisionShared.shared.full()
        let corrupt = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).jpg")
        try Data("not an image".utf8).write(to: corrupt)
        defer { try? FileManager.default.removeItem(at: corrupt) }
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-missing-\(UUID().uuidString).png")
        let urls = [try fixtureImageURL("photo.png"), corrupt, try fixtureImageURL("tiny.png"), missing, try fixtureImageURL("invoice.png")]
        let results = try await embedder.embeddings(urls.map { .image($0) }).collect()
        #expect(results.count == 5)
        for index in [0, 2, 4] {
            #expect(try results[index].get() == (try await embedder.embed(.image(urls[index]))))
        }
        for index in [1, 3] {
            #expect(throws: GemmbeddingsError.self) { try results[index].get() }
        }
        await #expect(throws: GemmbeddingsError.self) { try await embedder.embeddings(urls.map { .image($0) }).vectors() }
    }

    @Test func stoppingAStreamEarlyEndsIt() async throws {
        let embedder = try await VisionShared.shared.full()
        let image = try ImageSource.image(at: try fixtureImageURL("photo.png"))
        let start = Date()
        var received = 0
        for try await _ in embedder.embeddings(Array(repeating: image, count: 30).map { .image($0, detail: .maximum) }) {
            received += 1
            if received == 2 { break }
        }
        let elapsed = Date().timeIntervalSince(start)
        _ = try await embedder.embed(.query("flower"))
        print("stopped after \(received) of 30 in \(elapsed) s; next call finished \(Date().timeIntervalSince(start) - elapsed) s later")
        #expect(received == 2)
        #expect(Date().timeIntervalSince(start) < 6)
    }

    @Test func batchesOverlapStagesAndKeepMemoryFlat() async throws {
        let embedder = try await VisionShared.shared.full()
        let source = try ImageSource.image(at: try fixtureImageURL("photo.png"))
        let context = try #require(CGContext(
            data: nil, width: 4032, height: 3024, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.draw(source, in: CGRect(x: 0, y: 0, width: 4032, height: 3024))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try #require(context.makeImage()), nil)
        #expect(CGImageDestinationFinalize(destination))
        _ = try await embedder.embed(.image(url))

        var start = Date()
        for _ in 0..<6 { _ = try await embedder.embed(.image(url)) }
        let oneByOne = Date().timeIntervalSince(start)
        start = Date()
        _ = try await embedder.embeddings(Array(repeating: url, count: 6).map { .image($0) }).vectors()
        let batched = Date().timeIntervalSince(start)
        print("6 × 12 MP at .auto: one at a time \(oneByOne) s, as a batch \(batched) s")
        #expect(batched < oneByOne)

        func peak(_ count: Int) async throws -> Double {
            let sampler = FootprintSampler()
            let base = footprintMB()
            sampler.start()
            _ = try await embedder.embeddings(Array(repeating: url, count: count).map { .image($0, detail: .standard) }).vectors()
            return sampler.stop() - base
        }
        let small = try await peak(8), large = try await peak(40)
        print("peak memory over baseline: 8 images +\(Int(small)) MB, 40 images +\(Int(large)) MB")
        #expect(large - small < 150)
    }

    @Test func pdfStreamsDoNoWorkOnTheCaller() async throws {
        let embedder = try await VisionShared.shared.full()
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-missing-\(UUID().uuidString).pdf")
        let start = Date()
        let stream = embedder.embeddings([.pdfPage(missing, page: 0)])
        #expect(Date().timeIntervalSince(start) < 0.005)
        let results = try await stream.collect()
        #expect(throws: GemmbeddingsError.self) { try results[0].get() }
        await #expect(throws: GemmbeddingsError.self) { try await embedder.pageCount(ofPDFAt: missing) }
    }

    @Test func tokenCountMatchesWhatEmbedUses() async throws {
        let embedder = try await VisionShared.shared.full()
        for fixture in try loadFixtures() {
            let expected = embedder.tokenizer.encode(fixture.prompt.apply(to: fixture.text), maxLength: .max).count
            #expect(try await embedder.tokenCount(of: .text(fixture.text, prompt: fixture.prompt)) == expected)
        }
        let decoder = JSONDecoder()
        struct Sized: Decodable { let image: String; let detail: String; let tokens: Int?; let text: String? }
        let url = try #require(Bundle.module.url(forResource: "Fixtures/vision", withExtension: "json"))
        for fixture in try decoder.decode([Sized].self, from: Data(contentsOf: url)) where fixture.text == nil {
            let detail = VisionFixture(image: fixture.image, detail: fixture.detail, text: nil, embedding: []).imageDetail
            let count = try await embedder.tokenCount(of: .image(try fixtureImageURL(fixture.image), detail: detail))
            let tokens = try #require(fixture.tokens)
            #expect(count == tokens + 4, "\(fixture.image) \(fixture.detail)")
        }
        let long = String(repeating: "the sync engine merges every field ", count: 400)
        #expect(try await embedder.tokenCount(of: .document(long)) > embedder.maxTokens)
        #expect(try await embedder.willTruncate(.document(long)))
        #expect(try await embedder.willTruncate(.document("short note")) == false)
    }

    @Test func tooLongFailsOnlyThatItem() async throws {
        let embedder = try await VisionShared.shared.full()
        let long = String(repeating: "the sync engine merges every field ", count: 400)
        let results = try await embedder.embeddings([
            .document("short note"),
            Input([.text(long)], prompt: .document(title: nil), truncation: .none),
            .document(long),
        ]).collect()
        #expect(try results[0].get() == (try await embedder.embed(.document("short note"))))
        #expect(throws: GemmbeddingsError.tooLong(limit: embedder.maxTokens)) { try results[1].get() }
        #expect(try results[2].get() == (try await embedder.embed(.document(long))))
    }

    @Test func mixedBatchesMatchSingleCalls() async throws {
        let embedder = try await VisionShared.shared.full()
        let invoice = try ImageSource.image(at: try fixtureImageURL("invoice.png"))
        let pdf = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-\(UUID().uuidString).pdf")
        defer { try? FileManager.default.removeItem(at: pdf) }
        var box = CGRect(x: 0, y: 0, width: 425, height: 550)
        let context = try #require(CGContext(pdf as CFURL, mediaBox: &box, nil))
        context.beginPDFPage(nil)
        context.draw(invoice, in: box)
        context.endPDFPage()
        context.closePDF()
        let inputs: [Input] = [
            .image(try fixtureImageURL("photo.png")), .pdfPage(pdf, page: 0), .document("dentist invoice, paid in March"),
            .query("dentist bill"), .image(invoice, detail: .low), Input([.text("Invoice: "), .imageFile(try fixtureImageURL("invoice.png"))]),
        ]
        let batch = try await embedder.embeddings(inputs).vectors()
        for (index, input) in inputs.enumerated() {
            let single = try await embedder.embed(input)
            print("mixed batch input \(index): identical \(batch[index] == single), cosine \(cosine(batch[index], single))")
            #expect(cosine(batch[index], single) >= 0.9995, "input \(index)")
        }
    }

    @Test func visionLoadsOnlyWhenAsked() async throws {
        try await ModelStore.install(.vision, from: modelDirectory!)
        let embedder = try await Embedder.load(from: modelDirectory!)
        let image = try ImageSource.image(at: try fixtureImageURL("tiny.png"))
        #expect(!embedder.isLoaded(.images))
        await #expect(throws: GemmbeddingsError.notLoaded("vision")) {
            try await embedder.embed(.image(image))
        }
        try await embedder.load(.queries)
        try await embedder.load(.images)
        #expect(embedder.isLoaded(.images))
        _ = try await embedder.embed(.image(image))
        _ = try await embedder.embed(.query("flower"))
        embedder.unload(.images)
        #expect(!embedder.isLoaded(.images))
        #expect(embedder.loadedFunctions == [embedder.functions[0].name])
        embedder.unload()
        #expect(!embedder.isLoaded(.queries))
        #expect(embedder.loadedFunctions.isEmpty)
    }
}

func footprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    _ = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return Double(info.phys_footprint) / 1_048_576
}

final class FootprintSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var peak = 0.0
    private var running = true

    func start() {
        Thread.detachNewThread {
            while self.lock.withLock({ self.running }) {
                let now = footprintMB()
                self.lock.withLock { self.peak = max(self.peak, now) }
                usleep(1000)
            }
        }
    }

    func stop() -> Double {
        lock.withLock {
            running = false
            return peak
        }
    }
}

