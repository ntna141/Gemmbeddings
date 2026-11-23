import Foundation

public enum GemmbeddingsError: Error, Equatable, LocalizedError {
    case invalidAsset(String)
    case unsupported(String)
    case predictionFailed(String)
    case downloadFailed(String)
    case notLoaded(String)
    case notInstalled(String)
    case tooLong(limit: Int)

    var isPerItem: Bool {
        switch self {
        case .tooLong, .invalidAsset: true
        default: false
        }
    }

    public var errorDescription: String? {
        switch self {
        case .invalidAsset(let reason): "Invalid Gemmbeddings asset: \(reason)"
        case .unsupported(let reason): "Gemmbeddings unsupported: \(reason)"
        case .predictionFailed(let reason): "Gemmbeddings prediction failed: \(reason)"
        case .downloadFailed(let reason): "Gemmbeddings download failed: \(reason)"
        case .notLoaded(let name): "Gemmbeddings \(name) is not loaded; call load first"
        case .notInstalled(let component): "Gemmbeddings \(component) model is not installed"
        case .tooLong(let limit): "Gemmbeddings input is longer than \(limit) tokens"
        }
    }
}

public enum Prompt: Sendable, Equatable {
    case document(title: String?)
    case searchQuery
    case questionAnswering
    case factChecking
    case codeRetrieval
    case classification
    case clustering
    case sentenceSimilarity
    case none

    public func apply(to text: String) -> String {
        switch self {
        case .document(let title): "title: \(title ?? "none") | text: \(text)"
        case .searchQuery: "task: search result | query: \(text)"
        case .questionAnswering: "task: question answering | query: \(text)"
        case .factChecking: "task: fact checking | query: \(text)"
        case .codeRetrieval: "task: code retrieval | query: \(text)"
        case .classification: "task: classification | query: \(text)"
        case .clustering: "task: clustering | query: \(text)"
        case .sentenceSimilarity: "task: sentence similarity | query: \(text)"
        case .none: text
        }
    }
}

public enum Dimensions: Int, Sendable, CaseIterable {
    case d768 = 768
    case d512 = 512
    case d256 = 256
    case d128 = 128
}

extension Dimensions {
    public func truncate(_ vector: [Float]) -> [Float] {
        let head = vector.prefix(rawValue)
        let norm = head.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
        guard norm > 0 else { return Array(head) }
        return head.map { $0 / norm }
    }
}
