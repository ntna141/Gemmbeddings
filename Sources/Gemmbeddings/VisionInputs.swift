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

    func writeChannelsFirst(rows gridRows: Int, cols gridCols: Int, stride: Int, to destination: UnsafeMutablePointer<Float16>) {
        data.withUnsafeBytes { raw in
            let bf16 = raw.baseAddress!.assumingMemoryBound(to: UInt16.self)
            var xVals = [Float](repeating: 0, count: gridCols)
            for c in 0..<Self.hiddenSize {
                for x in 0..<gridCols {
                    xVals[x] = Float(bitPattern: UInt32(bf16[x * Self.hiddenSize + c]) << 16)
                }
                let dst = destination + c * stride
                xVals.withUnsafeBufferPointer { xv in
                    let xp = xv.baseAddress!
                    for y in 0..<gridRows {
                        let yv = Float(bitPattern: UInt32(bf16[(rows + y) * Self.hiddenSize + c]) << 16)
                        let rowDst = dst + y * gridCols
                        for x in 0..<gridCols {
                            rowDst[x] = Float16(xp[x] + yv)
                        }
                    }
                }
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
        let bytes = src.baseAddress!.assumingMemoryBound(to: UInt8.self)
        let outRowStride = newWidth * 3
        var output = Data(count: outRowStride * height)
        let rOff = offsets.red
        let gOff = offsets.green
        let bOff = offsets.blue
        let chunks = height * width >= 65_536 ? min(max(ProcessInfo.processInfo.activeProcessorCount, 1), height) : 1
        let rowsPer = (height + chunks - 1) / chunks
        kernel.starts.withUnsafeBufferPointer { starts in
            kernel.offsets.withUnsafeBufferPointer { wOffsets in
                kernel.counts.withUnsafeBufferPointer { wCounts in
                    kernel.weights.withUnsafeBufferPointer { weights in
                        let sP = UncheckedPointer(starts.baseAddress!)
                        let oP = UncheckedPointer(wOffsets.baseAddress!)
                        let cP = UncheckedPointer(wCounts.baseAddress!)
                        let wP = UncheckedPointer(weights.baseAddress!)
                        let bP = UncheckedPointer(bytes)
                        output.withUnsafeMutableBytes { raw in
                            let dst = UncheckedMutablePointer(raw.baseAddress!.assumingMemoryBound(to: UInt8.self))
                            let work: @Sendable (Int) -> Void = { chunk in
                                let y0 = chunk * rowsPer
                                let y1 = min(y0 + rowsPer, height)
                                let src = bP.base
                                let out = dst.base
                                let starts = sP.base
                                let offsets = oP.base
                                let counts = cP.base
                                let weights = wP.base
                                for y in y0..<y1 {
                                    let base = y * rowStride
                                    let outBase = y * outRowStride
                                    for x in 0..<newWidth {
                                        var r: Float = 0
                                        var g: Float = 0
                                        var b: Float = 0
                                        var at = base + starts[x] * pixelStride
                                        let start = offsets[x]
                                        let end = start + counts[x]
                                        for k in start..<end {
                                            let w = weights[k]
                                            r += Float(src[at + rOff]) * w
                                            g += Float(src[at + gOff]) * w
                                            b += Float(src[at + bOff]) * w
                                            at += pixelStride
                                        }
                                        let o = outBase + x * 3
                                        out[o] = UInt8(clamping: Int((r + 0.5).rounded(.down)))
                                        out[o + 1] = UInt8(clamping: Int((g + 0.5).rounded(.down)))
                                        out[o + 2] = UInt8(clamping: Int((b + 0.5).rounded(.down)))
                                    }
                                }
                            }
                            if chunks == 1 {
                                work(0)
                            } else {
                                DispatchQueue.concurrentPerform(iterations: chunks, execute: work)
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
        let bytes = src.baseAddress!.assumingMemoryBound(to: UInt8.self)
        let rowBytes = width * 3
        var output = Data(count: rowBytes * newHeight)
        let chunks = height * width >= 65_536 ? min(max(ProcessInfo.processInfo.activeProcessorCount, 1), newHeight) : 1
        let rowsPer = (newHeight + chunks - 1) / chunks
        kernel.starts.withUnsafeBufferPointer { starts in
            kernel.offsets.withUnsafeBufferPointer { wOffsets in
                kernel.counts.withUnsafeBufferPointer { wCounts in
                    kernel.weights.withUnsafeBufferPointer { weights in
                        let sP = UncheckedPointer(starts.baseAddress!)
                        let oP = UncheckedPointer(wOffsets.baseAddress!)
                        let cP = UncheckedPointer(wCounts.baseAddress!)
                        let wP = UncheckedPointer(weights.baseAddress!)
                        let bP = UncheckedPointer(bytes)
                        output.withUnsafeMutableBytes { raw in
                            let dst = UncheckedMutablePointer(raw.baseAddress!.assumingMemoryBound(to: UInt8.self))
                            let work: @Sendable (Int) -> Void = { chunk in
                                let y0 = chunk * rowsPer
                                let y1 = min(y0 + rowsPer, newHeight)
                                let src = bP.base
                                let out = dst.base
                                let starts = sP.base
                                let offsets = oP.base
                                let counts = cP.base
                                let weights = wP.base
                                var accum = [Float](repeating: 0, count: rowBytes)
                                accum.withUnsafeMutableBufferPointer { accBuf in
                                    let row = accBuf.baseAddress!
                                    for y in y0..<y1 {
                                        let startRow = starts[y]
                                        let wStart = offsets[y]
                                        let tapCount = counts[y]
                                        if tapCount == 0 {
                                            for i in 0..<rowBytes { row[i] = 0 }
                                        } else {
                                            let firstBase = startRow * rowBytes
                                            let w0 = weights[wStart]
                                            for i in 0..<rowBytes {
                                                row[i] = Float(src[firstBase + i]) * w0
                                            }
                                            for tap in 1..<tapCount {
                                                let srcBase = (startRow + tap) * rowBytes
                                                let w = weights[wStart + tap]
                                                for i in 0..<rowBytes {
                                                    row[i] += Float(src[srcBase + i]) * w
                                                }
                                            }
                                        }
                                        let outBase = y * rowBytes
                                        for i in 0..<rowBytes {
                                            out[outBase + i] = UInt8(clamping: Int((row[i] + 0.5).rounded(.down)))
                                        }
                                    }
                                }
                            }
                            if chunks == 1 {
                                work(0)
                            } else {
                                DispatchQueue.concurrentPerform(iterations: chunks, execute: work)
                            }
                        }
                    }
                }
            }
        }
        return output
    }
}

private struct UncheckedPointer<T>: @unchecked Sendable {
    let base: UnsafePointer<T>
    init(_ base: UnsafePointer<T>) { self.base = base }
}

private struct UncheckedMutablePointer<T>: @unchecked Sendable {
    let base: UnsafeMutablePointer<T>
    init(_ base: UnsafeMutablePointer<T>) { self.base = base }
}

private let byteToFloat16LUT: [Float16] = (0..<256).map { Float16(Float($0) / 255) }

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
        func zeroArray(_ shape: [Int]) throws -> MLMultiArray {
            let a = try MLMultiArray.contiguousFloat16(shape: shape)
            memset(a.dataPointer, 0, a.count * 2)
            return a
        }
        func rawArray(_ shape: [Int]) throws -> MLMultiArray {
            try MLMultiArray.contiguousFloat16(shape: shape)
        }
        self.tokens = (rows / Self.pool) * (cols / Self.pool)
        budget = tokens

        let quarter = Self.headDim / 4
        let inverse = (0..<quarter).map { 1 / pow(Self.theta, Double(2 * $0) / Double(Self.headDim / 2)) }
        var cosX = [Float16](repeating: 0, count: quarter * cols)
        var sinX = [Float16](repeating: 0, count: quarter * cols)
        var negSinX = [Float16](repeating: 0, count: quarter * cols)
        var cosY = [Float16](repeating: 0, count: quarter * rows)
        var sinY = [Float16](repeating: 0, count: quarter * rows)
        var negSinY = [Float16](repeating: 0, count: quarter * rows)
        for j in 0..<quarter {
            let inv = inverse[j]
            for x in 0..<cols {
                let a = Double(x) * inv
                let s = Float16(Foundation.sin(a))
                cosX[j * cols + x] = Float16(Foundation.cos(a))
                sinX[j * cols + x] = s
                negSinX[j * cols + x] = -s
            }
            for y in 0..<rows {
                let a = Double(y) * inv
                let s = Float16(Foundation.sin(a))
                cosY[j * rows + y] = Float16(Foundation.cos(a))
                sinY[j * rows + y] = s
                negSinY[j * rows + y] = -s
            }
        }
        let validPatches = rows * cols
        let ninth = Float16(1.0 / Double(Self.pool * Self.pool))

        patches = try zeroArray([1, 768, 1, n])
        positions = try zeroArray([1, 768, 1, n])
        mask = try rawArray([1, 1, n, 1])
        cos = try zeroArray([1, 1, Self.headDim, n])
        sin = try zeroArray([1, 1, Self.headDim, n])
        poolMatrix = try zeroArray([1, 1, tokens, n])

        let patchPointer = patches.dataPointer.assumingMemoryBound(to: Float16.self)
        let positionPointer = positions.dataPointer.assumingMemoryBound(to: Float16.self)
        let maskPointer = mask.dataPointer.assumingMemoryBound(to: Float16.self)
        let cosPointer = cos.dataPointer.assumingMemoryBound(to: Float16.self)
        let sinPointer = sin.dataPointer.assumingMemoryBound(to: Float16.self)
        let poolPointer = poolMatrix.dataPointer.assumingMemoryBound(to: Float16.self)

        maskPointer.update(repeating: 0, count: validPatches)
        if validPatches < n {
            (maskPointer + validPatches).update(repeating: -10_000, count: n - validPatches)
        }
        for j in 0..<quarter {
            let c0 = cosPointer + j * n
            let c1 = cosPointer + (j + quarter) * n
            let c2 = cosPointer + (j + 2 * quarter) * n
            let c3 = cosPointer + (j + 3 * quarter) * n
            let s0 = sinPointer + j * n
            let s1 = sinPointer + (j + quarter) * n
            let s2 = sinPointer + (j + 2 * quarter) * n
            let s3 = sinPointer + (j + 3 * quarter) * n
            cosX.withUnsafeBufferPointer { cx in
                sinX.withUnsafeBufferPointer { sx in
                    negSinX.withUnsafeBufferPointer { nsx in
                        let xOff = j * cols
                        for y in 0..<rows {
                            let base = y * cols
                            (c0 + base).update(from: cx.baseAddress! + xOff, count: cols)
                            (c1 + base).update(from: cx.baseAddress! + xOff, count: cols)
                            (s0 + base).update(from: nsx.baseAddress! + xOff, count: cols)
                            (s1 + base).update(from: sx.baseAddress! + xOff, count: cols)
                            let cy = cosY[j * rows + y]
                            let sy = sinY[j * rows + y]
                            let nsy = negSinY[j * rows + y]
                            (c2 + base).update(repeating: cy, count: cols)
                            (c3 + base).update(repeating: cy, count: cols)
                            (s2 + base).update(repeating: nsy, count: cols)
                            (s3 + base).update(repeating: sy, count: cols)
                        }
                    }
                }
            }
        }
        let tCols = cols / Self.pool
        for y in 0..<rows {
            let ty = (y / Self.pool) * tCols
            let pBase = y * cols
            for x in 0..<cols {
                let token = ty + x / Self.pool
                poolPointer[token * n + pBase + x] = ninth
            }
        }
        resized.data.withUnsafeBytes { raw in
            let pixels = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            byteToFloat16LUT.withUnsafeBufferPointer { lutBuf in
                let lut = lutBuf.baseAddress!
                for py in 0..<Self.patch {
                    for px in 0..<Self.patch {
                        let cBase = (py * Self.patch + px) * 3
                        let dstR = patchPointer + cBase * n
                        let dstG = patchPointer + (cBase + 1) * n
                        let dstB = patchPointer + (cBase + 2) * n
                        for y in 0..<rows {
                            let pRow = y * cols
                            var imgOff = ((y * Self.patch + py) * width + px) * 3
                            for x in 0..<cols {
                                let p = pRow + x
                                dstR[p] = lut[Int(pixels[imgOff])]
                                dstG[p] = lut[Int(pixels[imgOff + 1])]
                                dstB[p] = lut[Int(pixels[imgOff + 2])]
                                imgOff += Self.patch * 3
                            }
                        }
                    }
                }
            }
        }
        table.writeChannelsFirst(rows: rows, cols: cols, stride: n, to: positionPointer)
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
