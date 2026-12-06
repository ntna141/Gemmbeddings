@preconcurrency import CoreML
import CoreGraphics
import Foundation
import ImageIO

struct PositionTable: Sendable {
    static let hiddenSize = 768
    private let data: Data
    let rows: Int

    init(url: URL, rows: Int) throws {
        guard let data = try? Data(contentsOf: url, options: .alwaysMapped),
              data.count == 2 * rows * Self.hiddenSize * 2
        else { throw GemmbeddingsError.invalidAsset("missing or malformed \(url.lastPathComponent)") }
        self.data = data
        self.rows = rows
    }

    func write(x: Int, y: Int, to destination: UnsafeMutablePointer<Float16>) {
        data.withUnsafeBytes { raw in
            let bf16 = raw.bindMemory(to: UInt16.self)
            let xRow = x * Self.hiddenSize
            let yRow = (rows + y) * Self.hiddenSize
            for c in 0..<Self.hiddenSize {
                let value = Float(bitPattern: UInt32(bf16[xRow + c]) << 16) + Float(bitPattern: UInt32(bf16[yRow + c]) << 16)
                destination[c] = Float16(value)
            }
        }
    }
}

struct RGBImage: @unchecked Sendable {
    let width: Int
    let height: Int
    let rowStride: Int
    let pixelStride: Int
    let offsets: (red: Int, green: Int, blue: Int)
    let data: Data

    init(width: Int, height: Int, rgb: Data) {
        self.width = width
        self.height = height
        rowStride = width * 3
        pixelStride = 3
        offsets = (0, 1, 2)
        data = rgb
    }

    init(_ image: CGImage, direct: Bool = true) throws {
        guard image.width > 0, image.height > 0 else { throw GemmbeddingsError.invalidAsset("empty image") }
        if direct, let decoded = Self.decoded(image) {
            self = decoded
            return
        }
        let width = image.width, height = image.height
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
        var rgba = Data(count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw GemmbeddingsError.invalidAsset("could not decode image") }
        self.width = width
        self.height = height
        rowStride = width * 4
        pixelStride = 4
        offsets = (0, 1, 2)
        data = rgba
    }

    private init(width: Int, height: Int, rowStride: Int, offsets: (Int, Int, Int), data: Data) {
        self.width = width
        self.height = height
        self.rowStride = rowStride
        pixelStride = 4
        self.offsets = offsets
        self.data = data
    }

    static func decoded(_ image: CGImage) -> RGBImage? {
        guard image.bitsPerComponent == 8, image.bitsPerPixel == 32, image.colorSpace?.model == .rgb,
              image.bytesPerRow >= image.width * 4
        else { return nil }
        let little: Bool
        switch image.byteOrderInfo {
        case .orderDefault, .order32Big: little = false
        case .order32Little: little = true
        default: return nil
        }
        let offsets: (Int, Int, Int)
        switch image.alphaInfo {
        case .noneSkipLast, .premultipliedLast: offsets = little ? (3, 2, 1) : (0, 1, 2)
        case .noneSkipFirst, .premultipliedFirst: offsets = little ? (2, 1, 0) : (1, 2, 3)
        default: return nil
        }
        guard let data = image.dataProvider?.data as Data?, data.count >= image.bytesPerRow * (image.height - 1) + image.width * 4
        else { return nil }
        return RGBImage(width: image.width, height: image.height, rowStride: image.bytesPerRow, offsets: offsets, data: data)
    }

    func resized(width newWidth: Int, height newHeight: Int) -> RGBImage {
        if newWidth == width && newHeight == height && pixelStride == 3 && rowStride == width * 3 { return self }
        let horizontal = data.withUnsafeBytes { source in
            Self.resampleHorizontal(
                source, offsets: offsets, width: width, height: height, rowStride: rowStride, pixelStride: pixelStride,
                to: newWidth)
        }
        let vertical = horizontal.withUnsafeBytes { source in
            Self.resampleVertical(source, width: newWidth, height: height, to: newHeight)
        }
        return RGBImage(width: newWidth, height: newHeight, rgb: vertical)
    }

    private struct ResampleKernel {
        let starts: [Int]
        let offsets: [Int]
        let counts: [Int]
        let weights: [Float]

        init(from count: Int, to newCount: Int) {
            let scale = Double(count) / Double(newCount)
            let filterScale = max(scale, 1)
            let support = 2.0 * filterScale
            var starts: [Int] = []
            var offsets: [Int] = []
            var counts: [Int] = []
            var weights: [Float] = []
            starts.reserveCapacity(newCount)
            offsets.reserveCapacity(newCount)
            counts.reserveCapacity(newCount)
            weights.reserveCapacity(newCount * max(Int(support.rounded(.up)) * 2 + 2, 4))
            for i in 0..<newCount {
                let center = (Double(i) + 0.5) * scale
                let low = max(Int(center - support + 0.5), 0)
                let high = min(Int(center + support + 0.5), count)
                var w = (low..<high).map { RGBImage.cubic((Double($0) - center + 0.5) / filterScale) }
                let total = w.reduce(0, +)
                if total != 0 { w = w.map { $0 / total } }
                starts.append(low)
                offsets.append(weights.count)
                counts.append(w.count)
                weights.append(contentsOf: w.map(Float.init))
            }
            self.starts = starts
            self.offsets = offsets
            self.counts = counts
            self.weights = weights
        }
    }

    private static func cubic(_ x: Double) -> Double {
        let a = -0.5
        let x = abs(x)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }

    private static func resampleHorizontal(
        _ src: UnsafeRawBufferPointer, offsets: (red: Int, green: Int, blue: Int), width: Int, height: Int,
        rowStride: Int, pixelStride: Int, to newWidth: Int
    ) -> Data {
        let kernel = ResampleKernel(from: width, to: newWidth)
        let bytes = src.bindMemory(to: UInt8.self)
        let outRowStride = newWidth * 3
        var output = Data(count: outRowStride * height)
        let rOff = offsets.red
        let gOff = offsets.green
        let bOff = offsets.blue
        kernel.starts.withUnsafeBufferPointer { starts in
            kernel.offsets.withUnsafeBufferPointer { wOffsets in
                kernel.counts.withUnsafeBufferPointer { wCounts in
                    kernel.weights.withUnsafeBufferPointer { weights in
                        output.withUnsafeMutableBytes { raw in
                            let dst = raw.bindMemory(to: UInt8.self)
                            for y in 0..<height {
                                let base = y * rowStride
                                let outBase = y * outRowStride
                                for x in 0..<newWidth {
                                    var sum = SIMD4<Float>.zero
                                    var at = base + starts[x] * pixelStride
                                    let start = wOffsets[x]
                                    let end = start + wCounts[x]
                                    for k in start..<end {
                                        let pixel = SIMD4<Float>(
                                            Float(bytes[at + rOff]),
                                            Float(bytes[at + gOff]),
                                            Float(bytes[at + bOff]),
                                            0)
                                        sum += pixel * weights[k]
                                        at += pixelStride
                                    }
                                    let o = outBase + x * 3
                                    dst[o] = UInt8(clamping: Int((sum[0] + 0.5).rounded(.down)))
                                    dst[o + 1] = UInt8(clamping: Int((sum[1] + 0.5).rounded(.down)))
                                    dst[o + 2] = UInt8(clamping: Int((sum[2] + 0.5).rounded(.down)))
                                }
                            }
                        }
                    }
                }
            }
        }
        return output
    }

    private static func resampleVertical(
        _ src: UnsafeRawBufferPointer, width: Int, height: Int, to newHeight: Int
    ) -> Data {
        let kernel = ResampleKernel(from: height, to: newHeight)
        let bytes = src.bindMemory(to: UInt8.self)
        let rowBytes = width * 3
        var output = Data(count: rowBytes * newHeight)
        var accum = [SIMD4<Float>](repeating: .zero, count: width)
        kernel.starts.withUnsafeBufferPointer { starts in
            kernel.offsets.withUnsafeBufferPointer { wOffsets in
                kernel.counts.withUnsafeBufferPointer { wCounts in
                    kernel.weights.withUnsafeBufferPointer { weights in
                        accum.withUnsafeMutableBufferPointer { row in
                            output.withUnsafeMutableBytes { raw in
                                let dst = raw.bindMemory(to: UInt8.self)
                                for y in 0..<newHeight {
                                    let startRow = starts[y]
                                    let wStart = wOffsets[y]
                                    let tapCount = wCounts[y]
                                    if tapCount == 0 {
                                        for x in 0..<width { row[x] = .zero }
                                    } else {
                                        let firstBase = startRow * rowBytes
                                        let w0 = weights[wStart]
                                        for x in 0..<width {
                                            let at = firstBase + x * 3
                                            row[x] = SIMD4<Float>(
                                                Float(bytes[at]),
                                                Float(bytes[at + 1]),
                                                Float(bytes[at + 2]),
                                                0) * w0
                                        }
                                        for tap in 1..<tapCount {
                                            let srcBase = (startRow + tap) * rowBytes
                                            let w = weights[wStart + tap]
                                            for x in 0..<width {
                                                let at = srcBase + x * 3
                                                let pixel = SIMD4<Float>(
                                                    Float(bytes[at]),
                                                    Float(bytes[at + 1]),
                                                    Float(bytes[at + 2]),
                                                    0)
                                                row[x] += pixel * w
                                            }
                                        }
                                    }
                                    let outBase = y * rowBytes
                                    for x in 0..<width {
                                        let sum = row[x]
                                        let o = outBase + x * 3
                                        dst[o] = UInt8(clamping: Int((sum[0] + 0.5).rounded(.down)))
                                        dst[o + 1] = UInt8(clamping: Int((sum[1] + 0.5).rounded(.down)))
                                        dst[o + 2] = UInt8(clamping: Int((sum[2] + 0.5).rounded(.down)))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return output
    }
}

struct VisionInputs: @unchecked Sendable {
    static let patch = 16
    static let pool = 3
    static let headDim = 64
    static let theta = 100.0

    let patches: MLMultiArray
    let positions: MLMultiArray
    let mask: MLMultiArray
    let cos: MLMultiArray
    let sin: MLMultiArray
    let poolMatrix: MLMultiArray
    let tokens: Int
    let budget: Int

    var provider: MLDictionaryFeatureProvider {
        try! MLDictionaryFeatureProvider(dictionary: [
            "patches": patches, "positions": positions, "mask": mask, "cos": cos, "sin": sin, "pool": poolMatrix,
        ])
    }

    static func targetSize(height: Int, width: Int, tokens: Int) -> (height: Int, width: Int) {
        let side = pool * patch
        guard height > 0, width > 0, tokens > 0 else { return (side, side) }
        let maxPatches = tokens * pool * pool
        let factor = (Double(maxPatches * patch * patch) / Double(height * width)).squareRoot()
        var h = Int((factor * Double(height) / Double(side)).rounded(.down)) * side
        var w = Int((factor * Double(width) / Double(side)).rounded(.down)) * side
        let longest = (maxPatches / (pool * pool)) * side
        if h == 0 {
            h = side
            w = max(side, min(Int((Double(width) / Double(height)).rounded(.down)) * side, longest))
        } else if w == 0 {
            w = side
            h = max(side, min(Int((Double(height) / Double(width)).rounded(.down)) * side, longest))
        }
        return (h, w)
    }

    init(image: RGBImage, tokens: Int, table: PositionTable) throws {
        let (height, width) = Self.targetSize(height: image.height, width: image.width, tokens: tokens)
        let resized = image.resized(width: width, height: height)
        let rows = height / Self.patch, cols = width / Self.patch
        let n = tokens * Self.pool * Self.pool
        func array(_ shape: [Int], _ fill: Float16) throws -> MLMultiArray {
            let a = try MLMultiArray.contiguousFloat16(shape: shape)
            a.dataPointer.assumingMemoryBound(to: Float16.self).update(repeating: fill, count: a.count)
            return a
        }
        patches = try array([1, n, 768], 0)
        positions = try array([1, n, 768], 0)
        mask = try array([1, 1, 1, n], -10000)
        cos = try array([1, 1, n, Self.headDim], 0)
        sin = try array([1, 1, n, Self.headDim], 0)
        poolMatrix = try array([1, tokens, n], 0)
        self.tokens = (rows / Self.pool) * (cols / Self.pool)
        budget = tokens

        let patchPointer = patches.dataPointer.assumingMemoryBound(to: Float16.self)
        let positionPointer = positions.dataPointer.assumingMemoryBound(to: Float16.self)
        let maskPointer = mask.dataPointer.assumingMemoryBound(to: Float16.self)
        let cosPointer = cos.dataPointer.assumingMemoryBound(to: Float16.self)
        let sinPointer = sin.dataPointer.assumingMemoryBound(to: Float16.self)
        let poolPointer = poolMatrix.dataPointer.assumingMemoryBound(to: Float16.self)
        let quarter = Self.headDim / 4
        let inverse = (0..<quarter).map { 1 / pow(Self.theta, Double(2 * $0) / Double(Self.headDim / 2)) }
        let ninth = Float16(1.0 / Double(Self.pool * Self.pool))
        resized.data.withUnsafeBytes { raw in
            let pixels = raw.bindMemory(to: UInt8.self)
            for y in 0..<rows {
                for x in 0..<cols {
                    let p = y * cols + x
                    let patchRow = patchPointer + p * 768
                    for py in 0..<Self.patch {
                        let rowStart = ((y * Self.patch + py) * width + x * Self.patch) * 3
                        let target = patchRow + py * Self.patch * 3
                        for i in 0..<(Self.patch * 3) {
                            target[i] = Float16(Float(pixels[rowStart + i]) / 255)
                        }
                    }
                    table.write(x: x, y: y, to: positionPointer + p * 768)
                    maskPointer[p] = 0
                    let cosRow = cosPointer + p * Self.headDim, sinRow = sinPointer + p * Self.headDim
                    for j in 0..<quarter {
                        let ax = Double(x) * inverse[j], ay = Double(y) * inverse[j]
                        let cx = Float16(Foundation.cos(ax)), sx = Float16(Foundation.sin(ax))
                        let cy = Float16(Foundation.cos(ay)), sy = Float16(Foundation.sin(ay))
                        cosRow[j] = cx
                        cosRow[j + quarter] = cx
                        cosRow[j + 2 * quarter] = cy
                        cosRow[j + 3 * quarter] = cy
                        sinRow[j] = -sx
                        sinRow[j + quarter] = sx
                        sinRow[j + 2 * quarter] = -sy
                        sinRow[j + 3 * quarter] = sy
                    }
                    let token = x / Self.pool + (cols / Self.pool) * (y / Self.pool)
                    poolPointer[token * n + p] = ninth
                }
            }
        }
    }
}

enum ImageSource {
    static func pixelSize(of source: CGImageSource) -> (width: Int, height: Int)? {
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int
        else { return nil }
        let orientation = properties[kCGImagePropertyOrientation] as? Int ?? 1
        return (5...8).contains(orientation) ? (height, width) : (width, height)
    }

    static func image(at url: URL) throws -> CGImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw GemmbeddingsError.invalidAsset("could not read image \(url.lastPathComponent)") }
        return try decode(source: source, label: url.lastPathComponent)
    }

    static func image(data: Data) throws -> CGImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw GemmbeddingsError.invalidAsset("could not read image data") }
        return try decode(source: source, label: "image data")
    }

    private static func decode(source: CGImageSource, label: String) throws -> CGImage {
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              var width = properties[kCGImagePropertyPixelWidth] as? Int,
              var height = properties[kCGImagePropertyPixelHeight] as? Int
        else { throw GemmbeddingsError.invalidAsset("could not read \(label)") }
        let orientation = properties[kCGImagePropertyOrientation] as? Int ?? 1
        if (5...8).contains(orientation) { swap(&width, &height) }
        let image = orientation == 1
            ? CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
            : CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: max(width, height),
            ] as CFDictionary)
        guard let image, image.width == width, image.height == height else {
            throw GemmbeddingsError.invalidAsset("could not decode \(label)")
        }
        return image
    }

    static func pageCount(at url: URL) throws -> Int {
        guard let document = CGPDFDocument(url as CFURL) else {
            throw GemmbeddingsError.invalidAsset("could not read PDF \(url.lastPathComponent)")
        }
        return document.numberOfPages
    }

    static func pdfPage(at url: URL, index: Int, pixels: Int) throws -> CGImage {
        guard let document = CGPDFDocument(url as CFURL), let page = document.page(at: index + 1) else {
            throw GemmbeddingsError.invalidAsset("could not read page \(index + 1) of \(url.lastPathComponent)")
        }
        let box = page.getBoxRect(.cropBox)
        let scale = (Double(pixels) / Double(box.width * box.height)).squareRoot()
        let width = max(Int((box.width * scale).rounded()), 1), height = max(Int((box.height * scale).rounded()), 1)
        guard let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw GemmbeddingsError.invalidAsset("could not render page \(index + 1)") }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.interpolationQuality = .high
        context.scaleBy(x: CGFloat(width) / box.width, y: CGFloat(height) / box.height)
        context.translateBy(x: -box.minX, y: -box.minY)
        context.drawPDFPage(page)
        guard let image = context.makeImage() else { throw GemmbeddingsError.invalidAsset("could not render page \(index + 1)") }
        return image
    }
}
