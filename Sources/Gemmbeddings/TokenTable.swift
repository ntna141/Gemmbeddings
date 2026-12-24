import Foundation

struct TokenTable: Sendable {
    static let hiddenSize = 512
    private static let scale = Float(hiddenSize).squareRoot()

    private let data: Data
    let rows: Int

    init(url: URL) throws {
        let rowBytes = Self.hiddenSize + 2
        guard let data = try? Data(contentsOf: url, options: .alwaysMapped),
              data.count > 0, data.count % rowBytes == 0
        else { throw GemmbeddingsError.invalidAsset("missing or malformed \(url.lastPathComponent)") }
        self.data = data
        rows = data.count / rowBytes
    }

    func writeChannelsFirst(_ ids: [Int32], to destination: UnsafeMutablePointer<Float16>, offset: Int, stride: Int) {
        guard !ids.isEmpty else { return }
        data.withUnsafeBytes { raw in
            let values = raw.bindMemory(to: Int8.self).baseAddress!
            let scales = rows * Self.hiddenSize
            for (i, id) in ids.enumerated() {
                let row = min(max(Int(id), 0), rows - 1)
                let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: scales + row * 2, as: UInt16.self))
                let factor = Float(Float16(bitPattern: bits)) * Self.scale
                let src = values + row * Self.hiddenSize
                let column = offset + i
                for c in 0..<Self.hiddenSize {
                    destination[c * stride + column] = Float16(Float(src[c]) * factor)
                }
            }
        }
    }

    func fillChannelsFirst(_ id: Int32, count: Int, to destination: UnsafeMutablePointer<Float16>, offset: Int, stride: Int) {
        guard count > 0 else { return }
        data.withUnsafeBytes { raw in
            let values = raw.bindMemory(to: Int8.self).baseAddress!
            let scales = rows * Self.hiddenSize
            let row = min(max(Int(id), 0), rows - 1)
            let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: scales + row * 2, as: UInt16.self))
            let factor = Float(Float16(bitPattern: bits)) * Self.scale
            let src = values + row * Self.hiddenSize
            for c in 0..<Self.hiddenSize {
                let value = Float16(Float(src[c]) * factor)
                (destination + c * stride + offset).update(repeating: value, count: count)
            }
        }
    }
}
