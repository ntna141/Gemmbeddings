import Foundation
import Testing
@testable import Gemmbeddings

@Test func evictionOrderRespectsCapacityAndReuse() {
    var order = [Int]()
    #expect(Embedder.touch(64, in: &order, limit: 2) == nil)
    #expect(Embedder.touch(80, in: &order, limit: 2) == nil)
    #expect(Embedder.touch(64, in: &order, limit: 2) == nil)
    #expect(Embedder.touch(144, in: &order, limit: 2) == 80)
    #expect(order == [64, 144])
    #expect(Embedder.touch(80, in: &order, limit: 2) == 64)
    #expect(order == [144, 80])
}

@Suite(.enabled(if: modelDirectory != nil, "set GEMMBEDDINGS_MODEL_DIR"), .serialized)
struct EvictionTests {
    @Test func textLimitKeepsMostRecentlyUsedModels() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!, configuration: .init(maxLoadedTextModels: 2))
        let a = Embedder.Resource.text(tokens: 64)
        let b = Embedder.Resource.text(tokens: 80)
        let c = Embedder.Resource.text(tokens: 144)
        try await embedder.load(resources: [a])
        try await embedder.load(resources: [b])
        try await embedder.load(resources: [a])
        try await embedder.load(resources: [c])
        #expect(await embedder.loadedResources == [a, c])
        try await embedder.load(resources: [b])
        #expect(await embedder.loadedResources == [c, b])
    }

    @Test(.enabled(if: modelDirectory.map { ModelStore.installedVisionBudgets(in: $0).count >= 3 } == true))
    func visionLimitKeepsMostRecentlyUsedModels() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!, configuration: .init(maxLoadedVisionModels: 2))
        let sizes = ModelStore.installedVisionBudgets(in: modelDirectory!)
        let first = try await embedder.visionModel(for: sizes[0])
        let second = try await embedder.visionModel(for: sizes[1])
        _ = try await embedder.visionModel(for: sizes[0])
        _ = try await embedder.visionModel(for: sizes[2])
        let recent = try await embedder.visionModel(for: sizes[0])
        let reopened = try await embedder.visionModel(for: sizes[1])
        #expect(first.model === recent.model)
        #expect(second.model !== reopened.model)
    }

    @Test(.enabled(if: modelDirectory.map { ModelStore.hasInstalledVision(in: $0) } == true))
    func unloadClearsVisionAssetsWithoutLoadedModel() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!)
        _ = try await embedder.visionAssets()
        #expect(await embedder.loadedResources.isEmpty)
        #expect(await embedder.hasLoadedResources)
        await embedder.unload()
        #expect(await !embedder.hasLoadedResources)
    }

    @Test(.enabled(if: modelDirectory.map { ModelStore.hasInstalledVision(in: $0) } == true))
    func idleTimerWaitsForLastCallAndClearsVisionAssets() async throws {
        let embedder = try await Embedder.load(from: modelDirectory!, configuration: .init(idleUnload: .milliseconds(100)))
        await embedder.beginUse()
        await embedder.beginUse()
        _ = try await embedder.visionAssets()
        await embedder.endUse()
        try await Task.sleep(for: .milliseconds(150))
        #expect(await embedder.hasLoadedResources)
        await embedder.endUse()
        let deadline = ContinuousClock.now + .seconds(2)
        while await embedder.hasLoadedResources, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await !embedder.hasLoadedResources)
    }
}
