import Accelerate
import Foundation

public enum Similarity {
    public struct Match: Sendable, Equatable {
        public let index: Int
        public let score: Float

        public init(index: Int, score: Float) {
            self.index = index
            self.score = score
        }
    }

    public static func dot(_ a: [Float], _ b: [Float]) -> Float {
        let count = min(a.count, b.count)
        guard count > 0 else { return 0 }
        var result: Float = 0
        vDSP_dotpr(a, 1, b, 1, &result, vDSP_Length(count))
        return result
    }

    public static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        let count = min(a.count, b.count)
        guard count > 0 else { return 0 }
        var product: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        vDSP_dotpr(a, 1, b, 1, &product, vDSP_Length(count))
        vDSP_svesq(a, 1, &normA, vDSP_Length(count))
        vDSP_svesq(b, 1, &normB, vDSP_Length(count))
        let denom = (normA * normB).squareRoot()
        return denom > 0 ? product / denom : 0
    }

    public static func scores(query: [Float], against vectors: [[Float]]) -> [Float] {
        guard !query.isEmpty else { return Array(repeating: 0, count: vectors.count) }
        var queryNormSquared: Float = 0
        vDSP_svesq(query, 1, &queryNormSquared, vDSP_Length(query.count))
        guard queryNormSquared > 0 else { return Array(repeating: 0, count: vectors.count) }
        return vectors.map { vector in
            let count = min(query.count, vector.count)
            guard count > 0 else { return 0 }
            var product: Float = 0
            var vectorNormSquared: Float = 0
            vDSP_dotpr(query, 1, vector, 1, &product, vDSP_Length(count))
            vDSP_svesq(vector, 1, &vectorNormSquared, vDSP_Length(count))
            let qNormSquared: Float
            if count == query.count {
                qNormSquared = queryNormSquared
            } else {
                var partial: Float = 0
                vDSP_svesq(query, 1, &partial, vDSP_Length(count))
                qNormSquared = partial
            }
            let denom = (qNormSquared * vectorNormSquared).squareRoot()
            return denom > 0 ? product / denom : 0
        }
    }

    public static func topK(query: [Float], in vectors: [[Float]], limit: Int) -> [Match] {
        guard limit > 0, !vectors.isEmpty else { return [] }
        let all = scores(query: query, against: vectors)
            .enumerated()
            .map { Match(index: $0.offset, score: $0.element) }
            .sorted { lhs, rhs in
                lhs.score != rhs.score ? lhs.score > rhs.score : lhs.index < rhs.index
            }
        return Array(all.prefix(limit))
    }
}
