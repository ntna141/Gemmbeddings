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
    #expect(ImageDetail.standard.tokens(width: 4032, height: 3024) == 280)
}
