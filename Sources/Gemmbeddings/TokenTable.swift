import Foundation

struct TokenTable: Sendable {
    static let hiddenSize = 512
    private static let scale = Float(hiddenSize).squareRoot()

    private let data: Data
    let rows: Int

    init(url: URL) throws {
        guard let data = try? Data(contentsOf: url, options: .alwaysMapped),
              data.count > 0, data.count % (Self.hiddenSize * 2) == 0
        else { throw GemmbeddingsError.invalidAsset("missing or malformed \(url.lastPathComponent)") }
        self.data = data
        rows = data.count / (Self.hiddenSize * 2)
    }

    func writeChannelsFirst(_ ids: [Int32], to destination: UnsafeMutablePointer<Float16>, offset: Int, stride: Int) {
        data.withUnsafeBytes { raw in
            let bf16 = raw.bindMemory(to: UInt16.self)
            for (i, id) in ids.enumerated() {
                let row = min(max(Int(id), 0), rows - 1) * Self.hiddenSize
                let column = offset + i
                for c in 0..<Self.hiddenSize {
                    destination[c * stride + column] = Float16(Float(bitPattern: UInt32(bf16[row + c]) << 16) * Self.scale)
                }
            }
        }
    }

    func write(_ ids: [Int32], to destination: UnsafeMutablePointer<Float16>) {
        data.withUnsafeBytes { raw in
            let bf16 = raw.bindMemory(to: UInt16.self)
            for (position, id) in ids.enumerated() {
                let row = min(max(Int(id), 0), rows - 1) * Self.hiddenSize
                let target = destination + position * Self.hiddenSize
                for column in 0..<Self.hiddenSize {
                    target[column] = Float16(Float(bitPattern: UInt32(bf16[row + column]) << 16) * Self.scale)
                }
            }
        }
    }
}
