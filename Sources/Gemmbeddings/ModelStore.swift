@preconcurrency import CoreML
import CryptoKit
import Foundation
import OSLog

private let log = Logger(subsystem: "Gemmbeddings", category: "ModelStore")

struct Manifest: Codable, Sendable, Equatable {
    struct Function: Codable, Sendable, Equatable {
        let name: String
        let tokens: Int
        let slots: Int
        let patches: Int?

        init(name: String, tokens: Int, slots: Int, patches: Int? = nil) {
            self.name = name
            self.tokens = tokens
            self.slots = slots
            self.patches = patches
        }
    }

    struct File: Codable, Sendable, Equatable {
        let path: String
        let size: Int64
        let sha256: String
    }

    let format: Int
    let functions: [Function]
    let files: [File]
    let positionRows: Int?
    let budgets: [Int]?
    let frames: Int?

    static let fileName = "manifest.json"

    init(
        format: Int, functions: [Function], files: [File] = [],
        positionRows: Int? = nil, budgets: [Int]? = nil, frames: Int? = nil
    ) {
        self.format = format
        self.functions = functions
        self.files = files
        self.positionRows = positionRows
        self.budgets = budgets
        self.frames = frames
    }

    init(contentsOf url: URL) throws {
        do {
            self = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        } catch {
            throw GemmbeddingsError.invalidAsset("unreadable \(url.lastPathComponent): \(error)")
        }
        guard format == 1 || format == 2, !functions.isEmpty else {
            throw GemmbeddingsError.invalidAsset("unsupported manifest format \(format)")
        }
    }

    var packages: [String] {
        var found: [String] = []
        for file in files {
            let first = String(file.path.prefix { $0 != "/" })
            if first.hasSuffix(".mlpackage"), !found.contains(first) { found.append(first) }
        }
        return found
    }

    var shared: [File] {
        files.filter { !$0.path.contains(".mlpackage/") }
    }

    func files(in package: String) -> [File] {
        files.filter { $0.path.hasPrefix(package + "/") }
    }

    func stamp(of package: String) -> String {
        (files(in: package) + shared.filter { $0.path == ModelStore.weightsFile }).map(\.sha256).sorted().joined(separator: ",")
    }
}

public enum ModelStore {
    public enum Component: String, Sendable, CaseIterable {
        case text
        case vision
        case audio

        var package: String {
            switch self {
            case .text: "GemmbeddingsText"
            case .vision: "GemmbeddingsVision"
            case .audio: "GemmbeddingsAudio"
            }
        }

        func directory(in root: URL) -> URL {
            switch self {
            case .text: root
            case .vision: root.appendingPathComponent("vision", isDirectory: true)
            case .audio: root.appendingPathComponent("audio", isDirectory: true)
            }
        }
    }

    static let tokenizerFile = "tokenizer.flat"
    static let tableFile = "embeddings.q8"
    static let positionsFile = "positions.bf16"
    static let melFile = "mel.f32"
    static let weightsFile = "weight.bin"
    private static let weightsInPackage = "Data/com.apple.CoreML/weights/weight.bin"
    private static let weightsWhenCompiled = "weights/weight.bin"

    public static let defaultSource = URL(
        string: "https://huggingface.co/nl1cs/gemmbeddings-text/resolve/cc066bf79c1d2e5d2e56e8ebcad68c2eeb035311"
    )!
    private static let supersededTextWeights: Set<String> = [
        "6006672004e1ea3852b5459a03b45743ecf2eb415e0e2f3af3cdac013a707d8c"
    ]

    public static var defaultDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "Gemmbeddings", directoryHint: .isDirectory)
    }

    public typealias Progress = @Sendable (_ file: String, _ completed: Int64, _ total: Int64) -> Void

    public enum SetupStep: Sendable, Equatable {
        case downloading(completedBytes: Int64, totalBytes: Int64)
        case preparing

        public var fraction: Double {
            switch self {
            case .downloading(let completed, let total):
                total > 0 ? min(max(Double(completed) / Double(total), 0), 1) : 0
            case .preparing:
                1
            }
        }
    }

    public static func isInstalled(_ component: Component = .text, in root: URL) -> Bool {
        isInstalled(component, packages: nil, in: root)
    }

    public static func isInstalled(_ capabilities: [Capability], in directory: URL) -> Bool {
        guard let needed = models(for: capabilities, in: directory) else { return false }
        return components(for: capabilities).allSatisfy {
            isInstalled($0, packages: packages($0, needed), in: directory)
        }
    }

    static func isInstalled(
        _ component: Component, packages wanted: [String]?, in root: URL, updatingFrom source: URL? = nil
    ) -> Bool {
        let directory = component.directory(in: root)
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else {
            return false
        }
        if component == .vision, manifest.format != 2 {
            return false
        }
        if component == .text, source == defaultSource, manifest.files.contains(where: { supersededTextWeights.contains($0.sha256) }) {
            return false
        }
        let manager = FileManager.default
        let sizesMatch = manifest.shared.allSatisfy { file in
            let url = directory.appendingPathComponent(file.path)
            return (try? manager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value == file.size
        }
        return sizesMatch && manager.fileExists(atPath: verifiedMarker(in: directory).path)
            && (wanted ?? manifest.packages).allSatisfy { compiledStamp($0, in: directory) == manifest.stamp(of: $0) }
    }

    static func installedVisionBudgets(in root: URL) -> [Int] {
        let directory = Component.vision.directory(in: root)
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else {
            return []
        }
        let manager = FileManager.default
        let sizesMatch = manifest.shared.allSatisfy { file in
            let url = directory.appendingPathComponent(file.path)
            return (try? manager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value == file.size
        }
        guard manifest.format == 2, sizesMatch, manager.fileExists(atPath: verifiedMarker(in: directory).path) else { return [] }
        return manifest.functions.filter {
            compiledStamp(visionPackage(name: $0.name), in: directory) == manifest.stamp(of: visionPackage(name: $0.name))
        }.map(\.tokens).sorted()
    }

    static func hasInstalledVision(in root: URL) -> Bool {
        !installedVisionBudgets(in: root).isEmpty
    }

    private static func hasInstalledText(in root: URL) -> Bool {
        guard let manifest = try? Manifest(contentsOf: root.appendingPathComponent(Manifest.fileName)) else { return false }
        let manager = FileManager.default
        let sizesMatch = manifest.shared.allSatisfy { file in
            let url = root.appendingPathComponent(file.path)
            return (try? manager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value == file.size
        }
        guard sizesMatch, manager.fileExists(atPath: verifiedMarker(in: root).path) else { return false }
        return manifest.packages.contains { compiledStamp($0, in: root) == manifest.stamp(of: $0) }
    }

    public static func isReady(_ capabilities: [Capability], in directory: URL) -> Bool {
        isReady(capabilities, in: directory, from: defaultSource)
    }

    public static func isReady(_ capabilities: [Capability], in directory: URL, from source: URL) -> Bool {
        guard let needed = models(for: capabilities, in: directory),
              components(for: capabilities).allSatisfy({
                  isInstalled($0, packages: packages($0, needed), in: directory, updatingFrom: source)
              }),
              let prepared = prepared(in: directory)
        else { return false }
        return needed.isSubset(of: prepared)
    }

    public static func diskSize(of component: Component? = nil, in directory: URL = defaultDirectory) -> Int64 {
        let manager = FileManager.default
        let root: URL
        let skipSubdirectories: Set<String>
        if let component {
            root = component.directory(in: directory)
            skipSubdirectories = component == .text ? ["vision", "audio"] : []
        } else {
            root = directory
            skipSubdirectories = []
        }
        guard manager.fileExists(atPath: root.path),
              let enumerator = manager.enumerator(
                  at: root, includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey], options: []
              )
        else { return 0 }
        var seen: Set<FileIdentity> = []
        var total: Int64 = 0
        for case let url as URL in enumerator {
            if enumerator.level == 1, skipSubdirectories.contains(url.lastPathComponent) {
                enumerator.skipDescendants()
                continue
            }
            guard let attributes = try? manager.attributesOfItem(atPath: url.path),
                  (attributes[.type] as? FileAttributeType) == .typeRegular
            else { continue }
            let size = (attributes[.size] as? NSNumber)?.int64Value ?? 0
            if let device = (attributes[.systemNumber] as? NSNumber)?.uint64Value,
               let inode = (attributes[.systemFileNumber] as? NSNumber)?.uint64Value {
                guard seen.insert(FileIdentity(device: device, inode: inode)).inserted else { continue }
            }
            total += size
        }
        return total
    }

    @concurrent public static func downloadSize(
        for capabilities: [Capability],
        from root: URL = defaultSource,
        to directory: URL = defaultDirectory,
        session: URLSession? = nil,
        headers: [String: String] = [:]
    ) async throws -> Int64 {
        let pending = pendingComponents(for: capabilities, in: directory, from: root)
        guard !pending.isEmpty else { return 0 }
        var total: Int64 = 0
        for component in pending {
            guard let plan = try await makeDownloadPlan(
                component, capabilities: capabilities, from: root, to: directory,
                session: session, headers: headers, prepareDirectory: false
            ) else { continue }
            defer { try? FileManager.default.removeItem(at: plan.remoteManifest) }
            total += plan.missing.reduce(Int64(0)) { $0 + $1.size }
        }
        return total
    }

    private struct FileIdentity: Hashable {
        let device: UInt64
        let inode: UInt64
    }

    private static func pendingComponents(for capabilities: [Capability], in directory: URL, from source: URL) -> [Component] {
        let existingModels = models(for: capabilities, in: directory)
        return components(for: capabilities).filter { component in
            switch component {
            case .text:
                guard let existingModels else { return true }
                return !isInstalled(.text, packages: packages(.text, existingModels), in: directory, updatingFrom: source)
            case .vision:
                guard let existingModels else { return true }
                return !isInstalled(.vision, packages: packages(.vision, existingModels), in: directory, updatingFrom: source)
            case .audio:
                return !isInstalled(.audio, packages: nil, in: directory, updatingFrom: source)
            }
        }
    }

    private static func packages(_ component: Component, _ models: Set<String>) -> [String]? {
        switch component {
        case .text:
            return models.filter {
                $0 != Embedder.visionModel && $0 != Embedder.audioModel && !$0.hasPrefix("vision_")
            }.sorted().map(package(size:))
        case .vision:
            let names = models.filter { $0.hasPrefix("vision_") }.sorted()
            return names.isEmpty ? nil : names.map(visionPackage(name:))
        case .audio:
            return nil
        }
    }

    @concurrent public static func prepare(
        _ capabilities: [Capability],
        from root: URL = defaultSource,
        to directory: URL = defaultDirectory,
        configuration: Embedder.Configuration = .init(),
        session: URLSession? = nil,
        headers: [String: String] = [:],
        progress: (@Sendable (SetupStep) -> Void)? = nil
    ) async throws {
        if isReady(capabilities, in: directory, from: root) { return }
        do {
            try await download(capabilities, from: root, to: directory, session: session, headers: headers) { completed, total in
                progress?(.downloading(completedBytes: completed, totalBytes: total))
            }
        } catch {
            try Task.checkCancellation()
            guard !(error is CancellationError), (error as? URLError)?.code != .cancelled,
                  root == defaultSource, isInstalled(capabilities, in: directory) else { throw error }
            log.warning("keeping the installed model after update failure: \(error.localizedDescription)")
        }
        let targets = Self.models(for: capabilities, in: directory) ?? []
        var warmed = prepared(in: directory) ?? []
        let unwarmed = targets.sorted().filter { !warmed.contains($0) }
        guard !unwarmed.isEmpty else { return }
        progress?(.preparing)
        let embedder = try await Embedder.load(from: directory, configuration: configuration)
        for name in unwarmed {
            if name.hasPrefix("vision_"), let budget = Int(name.dropFirst("vision_".count)) {
                try await embedder.loadVision(budget: budget)
                await embedder.unloadVision(budget: budget)
            } else if name == Embedder.visionModel {
                try await embedder.loadVision(for: capabilities)
                await embedder.unload(names: [name])
            } else {
                try await embedder.load(names: [name])
                await embedder.unload(names: [name])
            }
            warmed.insert(name)
            try record(warmed, in: directory)
        }
    }

    private static let system = ProcessInfo.processInfo.operatingSystemVersionString

    private static func preparedRecord(in directory: URL) -> URL {
        directory.appendingPathComponent(".gemmbeddings-prepared")
    }

    private static func prepared(in directory: URL) -> Set<String>? {
        guard let record = try? String(contentsOf: preparedRecord(in: directory), encoding: .utf8) else { return nil }
        let lines = record.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        return lines.first == system ? Set(lines.dropFirst()) : nil
    }

    private static func record(_ models: Set<String>, in directory: URL) throws {
        try ([system] + models.sorted()).joined(separator: "\n")
            .write(to: preparedRecord(in: directory), atomically: true, encoding: .utf8)
    }

    private static func components(for capabilities: [Capability]) -> [Component] {
        Component.allCases.filter { $0 == .text || capabilities.map(\.component).contains($0) }
    }

    private static func models(for capabilities: [Capability], in directory: URL) -> Set<String>? {
        guard let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) else { return nil }
        let vision = try? Manifest(contentsOf: Component.vision.directory(in: directory).appendingPathComponent(Manifest.fileName))
        let installedText = Set(manifest.functions.map(\.name).filter {
            compiledStamp(package(size: $0), in: directory) == manifest.stamp(of: package(size: $0))
        })
        return models(for: capabilities, in: manifest, vision: vision, installedText: installedText)
    }

    static func visionModels(for capabilities: [Capability], in manifest: Manifest) -> Set<String> {
        guard manifest.format == 2 else { return [Embedder.visionModel] }
        let available = manifest.budgets ?? manifest.functions.map(\.tokens).sorted()
        let selected = Set(Embedder.visionBudgets(for: capabilities, among: available))
        return Set(manifest.functions.filter { selected.contains($0.tokens) }.map(\.name))
    }

    static func models(
        for capabilities: [Capability], in manifest: Manifest, vision: Manifest? = nil, installedText: Set<String> = []
    ) -> Set<String> {
        let functions = manifest.functions.sorted { $0.tokens < $1.tokens }
        var textModels = Set<String>()
        var mediaModels = Set<String>()
        var cappedImages: [ImageDetail] = []
        var needsVision = false
        for capability in capabilities {
            switch capability {
            case .imagesUpTo(let detail):
                needsVision = true
                cappedImages.append(detail)
            case .images:
                needsVision = true
                textModels.formUnion(Embedder.textFunctions(for: .images, among: functions))
            case .audio:
                mediaModels.insert(Embedder.audioModel)
                textModels.formUnion(Embedder.textFunctions(for: .audio, among: functions))
            case .queries, .documents, .documentsUpTo:
                textModels.formUnion(Embedder.textFunctions(for: capability, among: functions))
            }
        }
        if needsVision {
            if let vision, vision.format == 2 {
                mediaModels.formUnion(visionModels(for: capabilities, in: vision))
            } else {
                mediaModels.insert(Embedder.visionModel)
            }
        }
        let availableText = textModels.union(installedText)
        for detail in cappedImages {
            textModels.formUnion(Embedder.textFunctions(for: .imagesUpTo(detail), among: functions, installed: availableText))
        }
        return textModels.union(mediaModels)
    }

    static func package(size name: String) -> String {
        "\(Component.text.package).\(name).mlpackage"
    }

    static func visionPackage(name: String) -> String {
        "\(Component.vision.package).\(name).mlpackage"
    }

    private static func model(in package: String, of component: Component) -> String {
        switch component {
        case .text:
            return String(package.dropFirst(component.package.count + 1).dropLast(".mlpackage".count))
        case .vision:
            let prefix = component.package + "."
            if package.hasPrefix(prefix) {
                return String(package.dropFirst(prefix.count).dropLast(".mlpackage".count))
            }
            return component.rawValue
        case .audio:
            return component.rawValue
        }
    }

    public static var backgroundSessionIdentifier: String {
        "\(Bundle.main.bundleIdentifier ?? "Gemmbeddings").gemmbeddings-download"
    }

    @concurrent public static func download(
        _ component: Component = .text,
        from root: URL = defaultSource,
        to rootDirectory: URL = defaultDirectory,
        session: URLSession? = nil,
        headers: [String: String] = [:],
        progress: Progress? = nil
    ) async throws {
        try await DirectoryGate.downloads.run(rootDirectory.standardizedFileURL) {
            guard let plan = try await makeDownloadPlan(
                component, capabilities: nil, from: root, to: rootDirectory, session: session, headers: headers
            ) else { return }
            defer { try? FileManager.default.removeItem(at: plan.remoteManifest) }
            let tracker = FileProgress(total: plan.totalBytes) { path, completed, total in
                progress?(path, completed, total)
            }
            for file in plan.existing {
                await tracker.update(file.path, bytes: file.size)
            }
            try await executeDownload(plan, keyPrefix: "", session: session, headers: headers, tracker: tracker)
        }
    }

    @concurrent public static func download(
        _ capabilities: [Capability],
        from root: URL = defaultSource,
        to rootDirectory: URL = defaultDirectory,
        session: URLSession? = nil,
        headers: [String: String] = [:],
        progress: (@Sendable (_ completedBytes: Int64, _ totalBytes: Int64) -> Void)? = nil
    ) async throws {
        try await DirectoryGate.downloads.run(rootDirectory.standardizedFileURL) {
            let pending = pendingComponents(for: capabilities, in: rootDirectory, from: root)
            guard !pending.isEmpty else { return }
            var plans: [DownloadPlan] = []
            defer {
                for plan in plans {
                    try? FileManager.default.removeItem(at: plan.remoteManifest)
                }
            }
            for component in pending {
                if let plan = try await makeDownloadPlan(
                    component, capabilities: capabilities, from: root, to: rootDirectory, session: session, headers: headers
                ) {
                    plans.append(plan)
                }
            }
            guard !plans.isEmpty else { return }
            let totalBytes = plans.reduce(Int64(0)) { $0 + $1.totalBytes }
            let tracker = FileProgress(total: totalBytes) { _, completed, total in
                progress?(completed, total)
            }
            for plan in plans {
                let prefix = "\(plan.component.rawValue)/"
                for file in plan.existing {
                    await tracker.update(prefix + file.path, bytes: file.size)
                }
            }
            for plan in plans {
                try await executeDownload(
                    plan, keyPrefix: "\(plan.component.rawValue)/", session: session, headers: headers, tracker: tracker)
            }
        }
    }

    private struct DownloadPlan: Sendable {
        let component: Component
        let base: URL
        let directory: URL
        let replacing: Bool
        let remoteManifest: URL
        let existing: [Manifest.File]
        let missing: [Manifest.File]
        let totalBytes: Int64
    }

    @concurrent private static func makeDownloadPlan(
        _ component: Component, capabilities: [Capability]?, from root: URL, to rootDirectory: URL,
        session: URLSession?, headers: [String: String], prepareDirectory: Bool = true
    ) async throws -> DownloadPlan? {
        let base = component.directory(in: root)
        let directory = component.directory(in: rootDirectory)
        let manager = FileManager.default
        if prepareDirectory {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        let manifestURL = directory.appendingPathComponent(Manifest.fileName)
        let remote = try await fetch(base.appendingPathComponent(Manifest.fileName), headers: headers, session: session ?? .shared)
        do {
            let manifest = try Manifest(contentsOf: remote)
            let unchanged = (try? Manifest(contentsOf: manifestURL)) == manifest
            let installedText: Set<String> =
                if component == .text, unchanged {
                    Set(manifest.functions.map(\.name).filter {
                        compiledStamp(package(size: $0), in: directory) == manifest.stamp(of: package(size: $0))
                    })
                } else {
                    []
                }
            let wanted: [String] =
                if component == .text, let capabilities {
                    packages(.text, models(for: capabilities, in: manifest, installedText: installedText)) ?? manifest.packages
                } else if component == .vision, manifest.format == 2, let capabilities {
                    packages(.vision, visionModels(for: capabilities, in: manifest)) ?? manifest.packages
                } else {
                    manifest.packages
                }
            if unchanged, isInstalled(component, packages: wanted, in: rootDirectory) {
                try? manager.removeItem(at: remote)
                return nil
            }
            let replacing = !unchanged && (
                (component == .vision && manager.fileExists(atPath: manifestURL.path)) ||
                (component == .text && hasInstalledText(in: rootDirectory))
            )
            if prepareDirectory, !unchanged, !replacing {
                try? manager.removeItem(at: verifiedMarker(in: directory))
            }

            let needed = manifest.shared + wanted
                .filter { !unchanged || compiledStamp($0, in: directory) != manifest.stamp(of: $0) }
                .flatMap(manifest.files(in:))
            let total = needed.reduce(Int64(0)) { $0 + $1.size }
            var existing: [Manifest.File] = []
            var missing: [Manifest.File] = []
            for file in needed {
                let destination = directory.appendingPathComponent(file.path)
                if manager.fileExists(atPath: destination.path), try await checksum(of: destination) == file.sha256 {
                    existing.append(file)
                } else {
                    missing.append(file)
                }
            }
            return DownloadPlan(
                component: component, base: base, directory: directory, replacing: replacing,
                remoteManifest: remote, existing: existing, missing: missing, totalBytes: total)
        } catch {
            try? manager.removeItem(at: remote)
            throw error
        }
    }

    @concurrent private static func executeDownload(
        _ plan: DownloadPlan, keyPrefix: String, session: URLSession?, headers: [String: String], tracker: FileProgress
    ) async throws {
        let manager = FileManager.default
        let directory: URL =
            if plan.replacing, plan.component == .vision {
                plan.directory.deletingLastPathComponent().appendingPathComponent(".gemmbeddings-vision-update")
            } else if plan.replacing, plan.component == .text {
                plan.directory.appendingPathComponent(".gemmbeddings-text-update")
            } else {
                plan.directory
            }
        defer {
            if plan.replacing { try? manager.removeItem(at: directory) }
        }
        if plan.replacing {
            if manager.fileExists(atPath: directory.path) { try manager.removeItem(at: directory) }
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
            for file in plan.existing {
                let source = plan.directory.appendingPathComponent(file.path)
                let target = directory.appendingPathComponent(file.path)
                try manager.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                do {
                    try manager.linkItem(at: source, to: target)
                } catch {
                    try manager.copyItem(at: source, to: target)
                }
            }
        }
        try await withThrowingTaskGroup(of: Void.self) { group in
            for file in plan.missing {
                group.addTask {
                    let url = plan.base.appendingPathComponent(file.path)
                    let key = keyPrefix + file.path
                    let temporary =
                        if let session {
                            try await fetch(url, headers: headers, session: session)
                        } else {
                            try await BackgroundDownloader.shared.file(at: url, headers: headers) {
                                await tracker.update(key, bytes: $0)
                            }
                        }
                    defer { try? FileManager.default.removeItem(at: temporary) }
                    let actual = try await checksum(of: temporary)
                    guard actual == file.sha256 else {
                        throw GemmbeddingsError.downloadFailed("\(file.path): checksum \(actual), expected \(file.sha256)")
                    }
                    let destination = directory.appendingPathComponent(file.path)
                    let manager = FileManager.default
                    try manager.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
                    try manager.moveItem(at: temporary, to: destination)
                    await tracker.update(key, bytes: file.size)
                }
            }
            try await group.waitForAll()
        }
        let manifestURL = directory.appendingPathComponent(Manifest.fileName)
        if manager.fileExists(atPath: manifestURL.path) { try manager.removeItem(at: manifestURL) }
        try manager.copyItem(at: plan.remoteManifest, to: manifestURL)
        try await compileIfNeeded(plan.component, directory: directory)
        finish(plan.component, directory: directory)
        if plan.replacing, plan.component == .vision {
            _ = try manager.replaceItemAt(plan.directory, withItemAt: directory)
            let root = plan.directory.deletingLastPathComponent()
            if let warmed = prepared(in: root) {
                try record(warmed.filter { $0 != Embedder.visionModel && !$0.hasPrefix("vision_") }, in: root)
            }
        } else if plan.replacing, plan.component == .text {
            let newManifest = try Manifest(contentsOf: manifestURL)
            let reused = Set(plan.existing.map { String($0.path.prefix { $0 != "/" }) })
            let stagedItems = try manager.contentsOfDirectory(atPath: directory.path)
            for item in stagedItems
            where item != Manifest.fileName && item != verifiedMarker(in: directory).lastPathComponent && !reused.contains(item) {
                let source = directory.appendingPathComponent(item)
                let destination = plan.directory.appendingPathComponent(item)
                if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
                try manager.moveItem(at: source, to: destination)
            }
            let validCompiled = Set(newManifest.packages.map { compiledURL($0, in: plan.directory).lastPathComponent })
            for item in (try? manager.contentsOfDirectory(atPath: plan.directory.path)) ?? []
            where item.hasPrefix(Component.text.package) && item.hasSuffix(".mlmodelc") {
                let name = String(item.dropLast(".mlmodelc".count)) + ".mlpackage"
                if !validCompiled.contains(item) || compiledStamp(name, in: plan.directory) != newManifest.stamp(of: name) {
                    try? manager.removeItem(at: plan.directory.appendingPathComponent(item))
                }
            }
            let targetManifest = plan.directory.appendingPathComponent(Manifest.fileName)
            if manager.fileExists(atPath: targetManifest.path) { try manager.removeItem(at: targetManifest) }
            try manager.moveItem(at: manifestURL, to: targetManifest)
            manager.createFile(atPath: verifiedMarker(in: plan.directory).path, contents: Data())
            if let warmed = prepared(in: plan.directory) {
                try record(warmed.filter { $0 == Embedder.visionModel || $0 == Embedder.audioModel || $0.hasPrefix("vision_") }, in: plan.directory)
            }
        }
    }

    public static func handleBackgroundEvents(
        forSession identifier: String, completionHandler: @escaping @Sendable () -> Void
    ) -> Bool {
        return BackgroundDownloader.shared.handleEvents(forSession: identifier, completionHandler: completionHandler)
    }

    @concurrent public static func install(_ component: Component = .text, from root: URL) async throws {
        if isInstalled(component, in: root) { return }
        let directory = component.directory(in: root)
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let waiting = manifest.packages.filter { compiledStamp($0, in: directory) != manifest.stamp(of: $0) }
        for file in manifest.shared + waiting.flatMap(manifest.files(in:)) {
            let actual = try await checksum(of: directory.appendingPathComponent(file.path))
            guard actual == file.sha256 else {
                throw GemmbeddingsError.invalidAsset("\(file.path): checksum \(actual), expected \(file.sha256)")
            }
        }
        try await compileIfNeeded(component, directory: directory)
        finish(component, directory: directory)
    }

    @concurrent public static func remove(_ component: Component = .text, from root: URL) async throws {
        let manager = FileManager.default
        let directory = component.directory(in: root)
        var names = [Manifest.fileName, verifiedMarker(in: directory).lastPathComponent]
        names += ((try? manager.contentsOfDirectory(atPath: directory.path)) ?? []).filter {
            $0.hasPrefix(component.package) && ($0.hasSuffix(".mlmodelc") || $0.hasSuffix(".mlpackage"))
        }
        if let manifest = try? Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName)) {
            names += manifest.shared.map { String($0.path.prefix { $0 != "/" }) }
            if let prepared = prepared(in: root) {
                var removed = Set(manifest.packages.map { model(in: $0, of: component) })
                if component == .vision { removed.insert(Embedder.visionModel) }
                try record(prepared.subtracting(removed), in: root)
            }
        }
        for name in Set(names) {
            let url = directory.appendingPathComponent(name)
            if manager.fileExists(atPath: url.path) { try manager.removeItem(at: url) }
        }
    }

    static func compiledURL(_ component: Component, in directory: URL) -> URL {
        compiledURL(component.package + ".mlpackage", in: directory)
    }

    static func compiledURL(size name: String, in directory: URL) -> URL {
        compiledURL(package(size: name), in: directory)
    }

    static func compiledURL(vision name: String, in directory: URL) -> URL {
        compiledURL(visionPackage(name: name), in: directory)
    }

    private static func compiledURL(_ package: String, in directory: URL) -> URL {
        directory.appendingPathComponent(String(package.dropLast(".mlpackage".count)) + ".mlmodelc")
    }

    static func compileIfNeeded(_ component: Component, directory: URL) async throws {
        try await DirectoryGate.compiles.run(directory.standardizedFileURL) {
            try await compile(component, directory: directory)
        }
    }

    @concurrent private static func compile(_ component: Component, directory: URL) async throws {
        let manifest = try Manifest(contentsOf: directory.appendingPathComponent(Manifest.fileName))
        let manager = FileManager.default
        let weights = directory.appendingPathComponent(weightsFile)
        let sharesWeights = manifest.shared.contains { $0.path == weightsFile }
        for package in manifest.packages {
            let wanted = manifest.stamp(of: package)
            let source = directory.appendingPathComponent(package)
            guard compiledStamp(package, in: directory) != wanted, manager.fileExists(atPath: source.path) else { continue }
            if sharesWeights {
                let inside = source.appendingPathComponent(weightsInPackage)
                try manager.createDirectory(at: inside.deletingLastPathComponent(), withIntermediateDirectories: true)
                if manager.fileExists(atPath: inside.path) { try manager.removeItem(at: inside) }
                try manager.linkItem(at: weights, to: inside)
            }
            let temporary = try await MLModel.compileModel(at: source)
            log.info("compiled \(package, privacy: .public)")
            let staged = directory.appendingPathComponent("\(UUID().uuidString).mlmodelc")
            do {
                try manager.moveItem(at: temporary, to: staged)
                if sharesWeights {
                    let copy = staged.appendingPathComponent(weightsWhenCompiled)
                    try manager.removeItem(at: copy)
                    try manager.linkItem(at: weights, to: copy)
                }
                try wanted.write(to: staged.appendingPathComponent(stampName), atomically: true, encoding: .utf8)
                let compiled = compiledURL(package, in: directory)
                if manager.fileExists(atPath: compiled.path) { try manager.removeItem(at: compiled) }
                try manager.moveItem(at: staged, to: compiled)
            } catch {
                try? manager.removeItem(at: temporary)
                try? manager.removeItem(at: staged)
                throw error
            }
            let root = component == .text ? directory : directory.deletingLastPathComponent()
            if let prepared = prepared(in: root) {
                var stale: Set<String> = [model(in: package, of: component)]
                if component == .vision { stale.insert(Embedder.visionModel) }
                try record(prepared.subtracting(stale), in: root)
            }
        }
    }

    private static func finish(_ component: Component, directory: URL) {
        let manager = FileManager.default
        manager.createFile(atPath: verifiedMarker(in: directory).path, contents: Data())
        for name in (try? manager.contentsOfDirectory(atPath: directory.path)) ?? []
        where name.hasPrefix(component.package) && name.hasSuffix(".mlpackage") {
            try? manager.removeItem(at: directory.appendingPathComponent(name))
        }
    }

    private static let stampName = "gemmbeddings-manifest"

    private static func compiledStamp(_ package: String, in directory: URL) -> String? {
        try? String(contentsOf: compiledURL(package, in: directory).appendingPathComponent(stampName), encoding: .utf8)
    }

    private static func verifiedMarker(in directory: URL) -> URL {
        directory.appendingPathComponent(".gemmbeddings-verified")
    }

    private static func fetch(_ url: URL, headers: [String: String], session: URLSession) async throws -> URL {
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        for (field, value) in headers {
            request.setValue(value, forHTTPHeaderField: field)
        }
        let (temporary, response) = try await session.download(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            try? FileManager.default.removeItem(at: temporary)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw GemmbeddingsError.downloadFailed("\(url.lastPathComponent): HTTP \(status)")
        }
        return temporary
    }

    static func checksum(of file: URL) async throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var digest = SHA256()
        while let chunk = try handle.read(upToCount: 4 << 20), !chunk.isEmpty {
            digest.update(data: chunk)
            try Task.checkCancellation()
            await Task.yield()
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

private actor DirectoryGate {
    static let downloads = DirectoryGate()
    static let compiles = DirectoryGate()
    private var running: [URL: Task<Void, Never>] = [:]

    func run(_ key: URL, _ work: @escaping @Sendable () async throws -> Void) async throws {
        let previous = running[key]
        let task = Task<Void, any Error> {
            await previous?.value
            try await work()
        }
        let marker = Task<Void, Never> {
            _ = try? await task.value
        }
        running[key] = marker
        defer {
            if running[key] == marker { running[key] = nil }
        }
        try await task.value
    }
}

private actor FileProgress {
    private var written: [String: Int64] = [:]
    private let total: Int64
    private let report: (@Sendable (String, Int64, Int64) async -> Void)?

    init(total: Int64, report: (@Sendable (String, Int64, Int64) async -> Void)?) {
        self.total = total
        self.report = report
    }

    func update(_ path: String, bytes: Int64) async {
        written[path] = bytes
        await report?(path, written.values.reduce(0, +), total)
    }
}
