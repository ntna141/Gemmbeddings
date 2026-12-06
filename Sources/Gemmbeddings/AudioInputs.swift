@preconcurrency import AVFoundation
import Accelerate
@preconcurrency import CoreML
import Foundation

enum AudioInput: Sendable {
    case file(URL)
    case samples([Float], sampleRate: Double)

    static let sampleRate = 16_000.0
    static let maxSamples = 480_000

    func decode() throws -> [Float] {
        switch self {
        case .samples(let samples, let rate):
            let mono = Array(samples.prefix(Int((Double(Self.maxSamples) * rate / Self.sampleRate).rounded(.up)) + 64))
            return try Self.resample(mono, from: rate)
        case .file(let url):
            return try Self.read(url)
        }
    }

    func sampleCount() -> Int? {
        switch self {
        case .samples(let samples, let rate):
            guard rate > 0 else { return nil }
            return Int((Double(samples.count) * Self.sampleRate / rate).rounded())
        case .file(let url):
            guard let file = try? AVAudioFile(forReading: url) else { return nil }
            let rate = file.processingFormat.sampleRate
            guard rate > 0 else { return nil }
            return Int((Double(file.length) * Self.sampleRate / rate).rounded())
        }
    }

    func exceeds(frames capacity: Int) -> Bool {
        guard let samples = sampleCount() else { return false }
        return samples > Self.maxSamples || AudioFeatures.validFrames(samples: samples) > capacity
    }

    private static func read(_ url: URL) throws -> [Float] {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw GemmbeddingsError.invalidAsset("could not read audio \(url.lastPathComponent)")
        }
        let format = file.processingFormat
        let wanted = AVAudioFrameCount(min(file.length, AVAudioFramePosition((Double(maxSamples) * format.sampleRate / sampleRate).rounded(.up)) + 64))
        guard wanted > 0, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: wanted) else {
            throw GemmbeddingsError.invalidAsset("empty audio \(url.lastPathComponent)")
        }
        do {
            try file.read(into: buffer, frameCount: wanted)
        } catch {
            throw GemmbeddingsError.invalidAsset("could not decode audio \(url.lastPathComponent)")
        }
        guard let channels = buffer.floatChannelData, buffer.frameLength > 0 else {
            throw GemmbeddingsError.invalidAsset("could not decode audio \(url.lastPathComponent)")
        }
        let count = Int(buffer.frameLength)
        let channelCount = Int(format.channelCount)
        var mono = [Float](repeating: 0, count: count)
        if format.isInterleaved {
            for channel in 0..<channelCount {
                vDSP_vadd(mono, 1, channels[0] + channel, channelCount, &mono, 1, vDSP_Length(count))
            }
        } else {
            for channel in 0..<channelCount {
                vDSP_vadd(mono, 1, channels[channel], 1, &mono, 1, vDSP_Length(count))
            }
        }
        if channelCount > 1 {
            var divisor = Float(channelCount)
            vDSP_vsdiv(mono, 1, &divisor, &mono, 1, vDSP_Length(count))
        }
        return try resample(mono, from: format.sampleRate)
    }

    private static func resample(_ samples: [Float], from rate: Double) throws -> [Float] {
        guard rate != sampleRate else { return Array(samples.prefix(maxSamples)) }
        guard rate > 0, !samples.isEmpty,
              let source = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
              let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: source, to: target),
              let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: AVAudioFrameCount(samples.count))
        else { throw GemmbeddingsError.invalidAsset("unsupported audio sample rate \(rate)") }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        let capacity = AVAudioFrameCount(Double(samples.count) * sampleRate / rate + 1024)
        guard let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else {
            throw GemmbeddingsError.invalidAsset("could not resample audio")
        }
        nonisolated(unsafe) var supplied = false
        var failure: NSError?
        let status = converter.convert(to: output, error: &failure) { _, state in
            if supplied {
                state.pointee = .endOfStream
                return nil
            }
            supplied = true
            state.pointee = .haveData
            return input
        }
        guard status != .error, let data = output.floatChannelData else {
            throw GemmbeddingsError.invalidAsset("could not resample audio: \(failure?.localizedDescription ?? "unknown")")
        }
        let expected = Int((Double(samples.count) * sampleRate / rate).rounded())
        return Array(UnsafeBufferPointer(start: data[0], count: min(Int(output.frameLength), expected, maxSamples)))
    }
}

struct MelFilters: Sendable {
    static let bins = 128
    static let frequencies = 257
    let matrix: [Float]

    init(url: URL) throws {
        guard let data = try? Data(contentsOf: url), data.count == Self.bins * Self.frequencies * 4 else {
            throw GemmbeddingsError.invalidAsset("missing or malformed \(url.lastPathComponent)")
        }
        let rows = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        var transposed = [Float](repeating: 0, count: rows.count)
        vDSP_mtrans(rows, 1, &transposed, 1, vDSP_Length(Self.frequencies), vDSP_Length(Self.bins))
        matrix = transposed
    }
}

private final class DFTSetup: @unchecked Sendable {
    let raw: OpaquePointer

    init(length: Int) {
        raw = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(length), .FORWARD)!
    }

    deinit {
        vDSP_DFT_DestroySetup(raw)
    }
}

struct AudioFeatures {
    static let frameLength = 320
    static let hop = 160
    static let fft = 512
    static let melFloor: Float = 0.001
    private static let window: [Float] = (0..<frameLength).map {
        Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(frameLength)))
    }
    private static let dft = DFTSetup(length: fft)

    static func validFrames(samples: Int) -> Int {
        let padded = (samples + 127) / 128 * 128
        let total = max((padded + frameLength / 2 - (frameLength + 1)) / hop + 1, 0)
        let valid = samples > frameLength / 2 ? (samples - frameLength / 2 + hop - 1) / hop : 0
        return min(total, valid)
    }

    static func tokens(frames: Int) -> Int {
        var count = frames
        for _ in 0..<2 { count = count > 0 ? (count - 1) / 2 + 1 : 0 }
        return count
    }

    static func logMel(_ samples: [Float], filters: MelFilters) -> (values: [Float], frames: Int) {
        let frames = validFrames(samples: samples.count)
        guard frames > 0 else { return ([], 0) }
        var padded = [Float](repeating: 0, count: frameLength / 2 + frames * hop + frameLength + 1)
        let copy = min(samples.count, padded.count - frameLength / 2)
        padded.replaceSubrange((frameLength / 2)..<(frameLength / 2 + copy), with: samples.prefix(copy))
        let half = fft / 2
        var magnitudes = [Float](repeating: 0, count: frames * MelFilters.frequencies)
        var even = [Float](repeating: 0, count: half), odd = [Float](repeating: 0, count: half)
        var real = [Float](repeating: 0, count: half), imaginary = [Float](repeating: 0, count: half)
        var frame = [Float](repeating: 0, count: fft)
        for index in 0..<frames {
            padded.withUnsafeBufferPointer { source in
                vDSP_vmul(source.baseAddress! + index * hop, 1, window, 1, &frame, 1, vDSP_Length(frameLength))
            }
            for i in frameLength..<fft { frame[i] = 0 }
            for i in 0..<half {
                even[i] = frame[2 * i]
                odd[i] = frame[2 * i + 1]
            }
            vDSP_DFT_Execute(dft.raw, even, odd, &real, &imaginary)
            let row = index * MelFilters.frequencies
            magnitudes[row] = abs(real[0]) / 2
            magnitudes[row + half] = abs(imaginary[0]) / 2
            for bin in 1..<half {
                magnitudes[row + bin] = (real[bin] * real[bin] + imaginary[bin] * imaginary[bin]).squareRoot() / 2
            }
        }
        var mel = [Float](repeating: 0, count: frames * MelFilters.bins)
        vDSP_mmul(magnitudes, 1, filters.matrix, 1, &mel, 1, vDSP_Length(frames), vDSP_Length(MelFilters.bins),
                  vDSP_Length(MelFilters.frequencies))
        var floor = melFloor
        vDSP_vsadd(mel, 1, &floor, &mel, 1, vDSP_Length(mel.count))
        var count = Int32(mel.count)
        vvlogf(&mel, mel, &count)
        return (mel, frames)
    }
}

struct AudioInputs: @unchecked Sendable {
    let mel: MLMultiArray
    let frameMask: MLMultiArray
    let tokens: Int
    let budget: Int

    var provider: MLDictionaryFeatureProvider {
        try! MLDictionaryFeatureProvider(dictionary: ["mel": mel, "frame_mask": frameMask])
    }

    init(samples: [Float], frames capacity: Int, filters: MelFilters) throws {
        let (values, frames) = AudioFeatures.logMel(samples, filters: filters)
        guard frames > 0 else { throw GemmbeddingsError.invalidAsset("audio is too short") }
        let used = min(frames, capacity)
        let half = (capacity - 1) / 2 + 1
        mel = try MLMultiArray.contiguousFloat16(shape: [1, 1, capacity, 128])
        frameMask = try MLMultiArray.contiguousFloat16(shape: [1, 1, half, 1])
        let melPointer = mel.dataPointer.assumingMemoryBound(to: Float16.self)
        melPointer.update(repeating: 0, count: mel.count)
        for i in 0..<(used * 128) { melPointer[i] = Float16(values[i]) }
        let maskPointer = frameMask.dataPointer.assumingMemoryBound(to: Float16.self)
        maskPointer.update(repeating: 0, count: half)
        maskPointer.update(repeating: 1, count: (used - 1) / 2 + 1)
        tokens = AudioFeatures.tokens(frames: used)
        budget = AudioFeatures.tokens(frames: capacity)
    }
}
