import Foundation
import Testing
@testable import Gemmbeddings

@Test func promptsMatchModelCard() {
    #expect(Prompt.searchQuery.apply(to: "dentist invoice") == "task: search result | query: dentist invoice")
    #expect(Prompt.document(title: nil).apply(to: "x") == "title: none | text: x")
    #expect(Prompt.document(title: "Receipt").apply(to: "x") == "title: Receipt | text: x")
    #expect(Prompt.none.apply(to: "x") == "x")
}

@Test func truncateRenormalizes() {
    let vector: [Float] = [3, 4] + [Float](repeating: 1, count: 766)
    let cut = Dimensions.d128.truncate(vector)
    #expect(cut.count == 128)
    let norm = cut.reduce(0) { $0 + $1 * $1 }.squareRoot()
    #expect(abs(norm - 1) < 1e-5)
}

@Test func planAssignsShortestFunctionAndPacks() {
    let functions = [Manifest.Function(name: "embed_64", tokens: 64, slots: 4),
                     Manifest.Function(name: "embed_512", tokens: 512, slots: 16)]
    let jobs = Embedder.plan([10, 10, 10, 10, 10, 10, 300, 900], functions: functions)
    #expect(jobs.map(\.function.name) == ["embed_64", "embed_64", "embed_512", "embed_512"])
    #expect(jobs.map(\.indexes) == [[0, 1, 2, 3], [4, 5], [6], [7]])
    #expect(Embedder.plan([40, 30, 20], functions: functions).map(\.indexes) == [[0, 2], [1]])
    #expect(Embedder.plan([70] + [Int](repeating: 100, count: 6), functions: functions).map(\.indexes) == [[0, 1, 2, 3, 4], [5, 6]])
}

@Test func planUsesOnlyAvailableFunctions() throws {
    let functions = [Manifest.Function(name: "embed_64", tokens: 64, slots: 4),
                     Manifest.Function(name: "embed_512", tokens: 512, slots: 16)]
    let jobs = try Embedder.plan([10, 300], functions: functions, available: ["embed_512"])
    #expect(jobs.map(\.function.name) == ["embed_512"])
    #expect(jobs[0].indexes == [0, 1])
    #expect(throws: GemmbeddingsError.notInstalled("embed_512")) {
        try Embedder.plan([10, 300], functions: functions, available: ["embed_64"])
    }
    #expect(throws: GemmbeddingsError.notInstalled("embed_64")) {
        try Embedder.plan([10], functions: functions, available: [])
    }
}

@Test func autoDetailPicksTheSmallestBudgetThatHoldsTheImage() {
    #expect(ImageDetail.auto.tokens(width: 300, height: 300) == 70)
    #expect(ImageDetail.auto.tokens(width: 640, height: 480) == 140)
    #expect(ImageDetail.auto.tokens(width: 1000, height: 600) == 280)
    #expect(ImageDetail.auto.tokens(width: 1179, height: 1000) == 560)
    #expect(ImageDetail.auto.tokens(width: 4032, height: 3024) == 1120)
    #expect(ImageDetail.auto.tokens(width: 4032, height: 3024, maxBudget: 508) == 280)
    #expect(ImageDetail.standard.tokens(width: 4032, height: 3024) == 280)
}

@Test func imagesUpToReusesAlreadyRequestedTextSize() throws {
    let json = """
        {"format":2,"functions":[
            {"name":"embed_64","tokens":64,"slots":4},
            {"name":"embed_80","tokens":80,"slots":4},
            {"name":"embed_144","tokens":144,"slots":4},
            {"name":"embed_288","tokens":288,"slots":8},
            {"name":"embed_512","tokens":512,"slots":16},
            {"name":"embed_576","tokens":576,"slots":8},
            {"name":"embed_1152","tokens":1152,"slots":16}
        ],"files":[]}
        """
    let manifest = try JSONDecoder().decode(Manifest.self, from: Data(json.utf8))
    #expect(ModelStore.models(for: [.queries, .documentsUpTo(500), .imagesUpTo(.standard)], in: manifest) == ["embed_512", "embed_64", "vision"])
    #expect(ModelStore.models(for: [.imagesUpTo(.standard)], in: manifest) == ["embed_288", "vision"])
    #expect(ModelStore.models(for: [.images], in: manifest) == ["embed_1152", "embed_144", "embed_288", "embed_576", "embed_80", "vision"])
    #expect(Embedder.visionBudgets(for: [.imagesUpTo(.standard)], among: ImageDetail.budgets) == [70, 140, 280])
    #expect(Embedder.visionBudgets(for: [.images], among: ImageDetail.budgets) == [70, 140, 280, 560, 1120])
}

@Test func targetSizeGuardsZeroDimensions() {
    #expect(VisionInputs.targetSize(height: 0, width: 100, tokens: 280) == (48, 48))
    #expect(VisionInputs.targetSize(height: 100, width: 0, tokens: 280) == (48, 48))
    #expect(VisionInputs.targetSize(height: 100, width: 100, tokens: 0) == (48, 48))
}

@Test func deliverMovesStagedFileWithoutLeavingCopiesBehind() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemmbeddings-dl-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: directory) }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

    let single = directory.appendingPathComponent("staged-one")
    try Data("weights".utf8).write(to: single)
    let claimed = try BackgroundDownloader.deliver(single, count: 1)[0]
    #expect(!FileManager.default.fileExists(atPath: single.path))
    #expect(try Data(contentsOf: claimed) == Data("weights".utf8))
    try FileManager.default.removeItem(at: claimed)
    #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)

    let shared = directory.appendingPathComponent("staged-two")
    try Data("shared".utf8).write(to: shared)
    let delivered = try BackgroundDownloader.deliver(shared, count: 2)
    #expect(delivered.count == 2)
    #expect(!FileManager.default.fileExists(atPath: shared.path))
    for file in delivered {
        #expect(try Data(contentsOf: file) == Data("shared".utf8))
        try FileManager.default.removeItem(at: file)
    }
    #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
}

@Test func staleDownloadCompletionDoesNotTouchNewerTaskStagingFile() async throws {
    let url = URL(string: "https://example.com/model.bin")!
    let staleID = 900_001
    let freshID = 900_002
    let staleFile = BackgroundDownloader.stagingURL(taskID: staleID)
    let freshFile = BackgroundDownloader.stagingURL(taskID: freshID)
    let directory = staleFile.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer {
        try? FileManager.default.removeItem(at: staleFile)
        try? FileManager.default.removeItem(at: freshFile)
    }
    try Data("stale".utf8).write(to: staleFile)
    try Data("fresh".utf8).write(to: freshFile)

    await BackgroundDownloader.shared.handle(.completed(staleID, url, nil, CancellationError()))
    #expect(!FileManager.default.fileExists(atPath: staleFile.path))
    #expect(FileManager.default.fileExists(atPath: freshFile.path))
    #expect(try Data(contentsOf: freshFile) == Data("fresh".utf8))
}

@Test func backgroundDownloadFinishingBeforeWaiterIsClaimed() async throws {
    let url = URL(string: "https://example.com/\(UUID().uuidString).bin")!
    let taskID = 900_003
    let staged = BackgroundDownloader.stagingURL(taskID: taskID)
    let directory = staged.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: staged) }
    try Data("downloaded in background".utf8).write(to: staged)

    await BackgroundDownloader.shared.handle(.completed(taskID, url, nil, nil))
    #expect(FileManager.default.fileExists(atPath: staged.path))

    let claimed = try await BackgroundDownloader.shared.file(at: url) { _ in }
    defer { try? FileManager.default.removeItem(at: claimed) }
    #expect(try Data(contentsOf: claimed) == Data("downloaded in background".utf8))
    #expect(!FileManager.default.fileExists(atPath: staged.path))
}

@Test func setupStepFractionComputesProgress() {
    #expect(ModelStore.SetupStep.downloading(completedBytes: 0, totalBytes: 0).fraction == 0)
    #expect(ModelStore.SetupStep.downloading(completedBytes: 25, totalBytes: 100).fraction == 0.25)
    #expect(ModelStore.SetupStep.downloading(completedBytes: 150, totalBytes: 100).fraction == 1)
    #expect(ModelStore.SetupStep.preparing.fraction == 1)
}

@Test func inputFactoriesDefaultToInstalledTruncationAndAcceptOverrides() {
    #expect(Input.query("q").truncation == .toInstalledSize)
    #expect(Input.document("d").truncation == .toInstalledSize)
    #expect(Input.document("d", truncation: .none).truncation == .none)
    #expect(Input.text("t", prompt: .codeRetrieval, truncation: .toModelMax).truncation == .toModelMax)
}

@Test func resourcesSortTextByTokensThenVisionThenAudio() {
    let resources: [Embedder.Resource] = [.audio, .text(tokens: 512), .vision, .text(tokens: 64)]
    #expect(resources.sorted() == [.text(tokens: 64), .text(tokens: 512), .vision, .audio])
}
