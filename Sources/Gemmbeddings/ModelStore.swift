@preconcurrency import CoreML
import CryptoKit
import Foundation
import Synchronization

public struct Manifest: Codable, Sendable, Equatable {
    public struct Function: Codable, Sendable, Equatable {
        public let name: String
        public let tokens: Int
        public let slots: Int
    }

    public struct File: Codable, Sendable, Equatable {
        public let path: String
        public let size: Int64
        public let sha256: String
    }

    public let format: Int
    public let functions: [Function]
    public let files: [File]

    static let fileName = "manifest.json"

    public init(contentsOf url: URL) throws {
        do {
            self = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        } catch {
            throw GemmbeddingsError.invalidAsset("unreadable \(url.lastPathComponent): \(error)")
        }
        guard format == 1, !functions.isEmpty else {
            throw GemmbeddingsError.invalidAsset("unsupported manifest format \(format)")
        }
    }

    var totalSize: Int64 { files.reduce(0) { $0 + $1.size } }
}

public enum ModelStore {
    static let package = "GemmbeddingsText"
    static let tokenizerFile = "tokenizer.json"
    static let tableFile = "embeddings.bf16"

    public typealias Progress = @Sendable (_ file: String, _ completed: Int64, _ total: Int64) -> Void

    public static func isInstalled(in directory: URL) -> Bool {
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else {
            return false
        }
        let manager = FileManager.default
        let sizesMatch = manifest.files.allSatisfy { file in
            let url = directory.appendingPathComponent(file.path)
            return (try? manager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value == file.size
        }
        return sizesMatch && manager.fileExists(atPath: verifiedMarker(in: directory).path)
            && compiledStamp(in: directory) == stamp(for: manifest)
    }

    public static var backgroundSessionIdentifier: String {
        "\(Bundle.main.bundleIdentifier ?? "Gemmbeddings").gemmbeddings-download"
    }

    public static func download(
        from base: URL, to directory: URL, session: URLSession? = nil, progress: Progress? = nil
    ) async throws {
        guard #available(iOS 18, macOS 15, *) else {
            throw GemmbeddingsError.unsupported("multifunction Core ML models need iOS 18 / macOS 15")
        }
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        let manifestURL = directory.appendingPathComponent(Manifest.fileName)
        let remote = try await fetch(base.appendingPathComponent(Manifest.fileName), session: session ?? .shared)
        defer { try? manager.removeItem(at: remote) }
        let manifest = try Manifest(contentsOf: remote)
        if let local = try? Manifest(contentsOf: manifestURL), local == manifest, isInstalled(in: directory) { return }
        try? manager.removeItem(at: verifiedMarker(in: directory))

        let written = Tally()
        @Sendable func report(_ path: String, _ bytes: Int64) {
            let completed = written.bytes.withLock { written in
                written[path] = bytes
                return written.values.reduce(0, +)
            }
            progress?(path, completed, manifest.totalSize)
        }
        var missing: [Manifest.File] = []
        for file in manifest.files {
            let destination = directory.appendingPathComponent(file.path)
            if manager.fileExists(atPath: destination.path), try checksum(of: destination) == file.sha256 {
                report(file.path, file.size)
            } else {
                missing.append(file)
            }
        }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for file in missing {
                group.addTask {
                    let url = base.appendingPathComponent(file.path)
                    let temporary =
                        if let session {
                            try await fetch(url, session: session)
                        } else {
                            try await BackgroundDownloader.shared.file(at: url) { report(file.path, $0) }
                        }
                    defer { try? FileManager.default.removeItem(at: temporary) }
                    let actual = try checksum(of: temporary)
                    guard actual == file.sha256 else {
                        throw GemmbeddingsError.downloadFailed("\(file.path): checksum \(actual), expected \(file.sha256)")
                    }
                    let destination = directory.appendingPathComponent(file.path)
                    let manager = FileManager.default
                    try manager.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
                    try manager.moveItem(at: temporary, to: destination)
                    report(file.path, file.size)
                }
            }
            try await group.waitForAll()
        }
        if manager.fileExists(atPath: manifestURL.path) { try manager.removeItem(at: manifestURL) }
        try manager.copyItem(at: remote, to: manifestURL)
        try await prepare(directory: directory)
        manager.createFile(atPath: verifiedMarker(in: directory).path, contents: Data())
    }

    public static func handleBackgroundEvents(
        forSession identifier: String, completionHandler: @escaping @Sendable () -> Void
    ) -> Bool {
        guard #available(iOS 18, macOS 15, *) else { return false }
        return BackgroundDownloader.shared.handleEvents(forSession: identifier, completionHandler: completionHandler)
    }

    public static func install(from directory: URL) async throws {
        guard #available(iOS 18, macOS 15, *) else {
            throw GemmbeddingsError.unsupported("multifunction Core ML models need iOS 18 / macOS 15")
        }
        if isInstalled(in: directory) { return }
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        for file in manifest.files {
            let actual = try checksum(of: directory.appendingPathComponent(file.path))
            guard actual == file.sha256 else {
                throw GemmbeddingsError.invalidAsset("\(file.path): checksum \(actual), expected \(file.sha256)")
            }
        }
        try await prepare(directory: directory)
        FileManager.default.createFile(atPath: verifiedMarker(in: directory).path, contents: Data())
    }

    public static func remove(from directory: URL) throws {
        let manager = FileManager.default
        var names = [package + ".mlmodelc", Manifest.fileName, verifiedMarker(in: directory).lastPathComponent]
        if let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) {
            names += Set(manifest.files.map { String($0.path.split(separator: "/").first!) })
        }
        for name in names {
            let url = directory.appendingPathComponent(name)
            if manager.fileExists(atPath: url.path) { try manager.removeItem(at: url) }
        }
    }

    static func compiledURL(in directory: URL) -> URL {
        directory.appendingPathComponent(package + ".mlmodelc")
    }

    @available(iOS 18, macOS 15, *)
    static func prepare(directory: URL) async throws {
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let wanted = stamp(for: manifest)
        if compiledStamp(in: directory) == wanted { return }
        let manager = FileManager.default
        let source = directory.appendingPathComponent(package + ".mlpackage")
        guard manager.fileExists(atPath: source.path) else {
            throw GemmbeddingsError.invalidAsset("missing \(source.lastPathComponent) in \(directory.path)")
        }
        let temporary = try await MLModel.compileModel(at: source)
        try wanted.write(to: temporary.appendingPathComponent(stampName), atomically: true, encoding: .utf8)
        let staged = directory.appendingPathComponent("\(package).\(UUID().uuidString).mlmodelc")
        try manager.moveItem(at: temporary, to: staged)
        let compiled = compiledURL(in: directory)
        if manager.fileExists(atPath: compiled.path) { try manager.removeItem(at: compiled) }
        try manager.moveItem(at: staged, to: compiled)
    }

    private static let stampName = "gemmbeddings-manifest"

    private static func stamp(for manifest: Manifest) -> String {
        manifest.files.filter { $0.path.hasPrefix(package + ".mlpackage/") }.map(\.sha256).sorted().joined(separator: ",")
    }

    private static func compiledStamp(in directory: URL) -> String? {
        try? String(contentsOf: compiledURL(in: directory).appendingPathComponent(stampName), encoding: .utf8)
    }

    private static func verifiedMarker(in directory: URL) -> URL {
        directory.appendingPathComponent(".gemmbeddings-verified")
    }

    private static func fetch(_ url: URL, session: URLSession) async throws -> URL {
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let (temporary, response) = try await session.download(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            try? FileManager.default.removeItem(at: temporary)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw GemmbeddingsError.downloadFailed("\(url.lastPathComponent): HTTP \(status)")
        }
        return temporary
    }

    static func checksum(of file: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var digest = SHA256()
        while let chunk = try handle.read(upToCount: 4 << 20), !chunk.isEmpty {
            digest.update(data: chunk)
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

@available(iOS 18, macOS 15, *)
private final class Tally: Sendable {
    let bytes = Mutex([String: Int64]())
}
