import CryptoKit
import Foundation

actor BackgroundDownloader {
    static let shared = BackgroundDownloader()
    static let identifier = ModelStore.backgroundSessionIdentifier

    fileprivate enum Event: Sendable {
        case failed(Int, any Error)
        case progress(URL, Int64)
        case completed(Int, URL, Data?, (any Error)?)
        case eventsFinished
    }

    private let delegate: Delegate
    private var session: URLSession?
    private var tasks: [URL: Task<URL, any Error>] = [:]
    private var continuations: [URL: CheckedContinuation<URL, any Error>] = [:]
    private var progress: [URL: @Sendable (Int64) async -> Void] = [:]
    private var resumeData: [URL: Data] = [:]
    private var failures: [Int: any Error] = [:]
    private var eventsCompletion: (@Sendable () -> Void)?

    private init() {
        let (stream, sink) = AsyncStream.makeStream(of: Event.self)
        delegate = Delegate(sink: sink)
        Task { [weak self] in
            for await event in stream {
                await self?.handle(event)
            }
        }
    }

    private func ensureSession() -> URLSession {
        if let session { return session }
        let configuration = URLSessionConfiguration.background(withIdentifier: Self.identifier)
        configuration.isDiscretionary = false
        configuration.sessionSendsLaunchEvents = true
        let created = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
        session = created
        return created
    }

    func file(at url: URL, progress handler: @escaping @Sendable (Int64) async -> Void) async throws -> URL {
        progress[url] = handler
        let download = tasks[url] ?? startDownload(for: url)
        let staged = try await download.value
        return try Self.deliver(staged)
    }

    private func startDownload(for url: URL) -> Task<URL, any Error> {
        let task = Task { [weak self] () throws -> URL in
            guard let self else { throw CancellationError() }
            return try await self.download(url)
        }
        tasks[url] = task
        return task
    }

    private func download(_ url: URL) async throws -> URL {
        defer {
            tasks[url] = nil
            progress[url] = nil
        }
        let session = ensureSession()
        let existing = await session.allTasks
        let staged = Self.stagingURL(for: url)
        if FileManager.default.fileExists(atPath: staged.path) {
            return staged
        }
        return try await withCheckedThrowingContinuation { continuation in
            continuations[url] = continuation
            let task: URLSessionTask
            if let running = existing.first(where: {
                Self.url(of: $0) == url && ($0.state == .running || $0.state == .suspended)
            }) {
                task = running
            } else if let data = resumeData.removeValue(forKey: url) {
                task = session.downloadTask(withResumeData: data)
            } else {
                task = session.downloadTask(with: url)
            }
            task.taskDescription = url.absoluteString
            task.resume()
        }
    }

    nonisolated func handleEvents(forSession identifier: String, completionHandler: @escaping @Sendable () -> Void) -> Bool {
        guard identifier == Self.identifier else { return false }
        Task { await self.registerEvents(completionHandler) }
        return true
    }

    private func registerEvents(_ completionHandler: @escaping @Sendable () -> Void) {
        eventsCompletion = completionHandler
        _ = ensureSession()
    }

    private func handle(_ event: Event) async {
        switch event {
        case .failed(let taskID, let error):
            failures[taskID] = error
        case .progress(let url, let bytes):
            await progress[url]?(bytes)
        case .completed(let taskID, let url, let resume, let error):
            if let resume { resumeData[url] = resume }
            let continuation = continuations.removeValue(forKey: url)
            let failure = failures.removeValue(forKey: taskID)
            let staged = Self.stagingURL(for: url)
            if let error = failure ?? error.map({ GemmbeddingsError.downloadFailed("\(url.lastPathComponent): \($0.localizedDescription)") }) {
                try? FileManager.default.removeItem(at: staged)
                continuation?.resume(throwing: error)
            } else if FileManager.default.fileExists(atPath: staged.path) {
                continuation?.resume(returning: staged)
            } else {
                continuation?.resume(throwing: GemmbeddingsError.downloadFailed("\(url.lastPathComponent): no file"))
            }
        case .eventsFinished:
            guard let completion = eventsCompletion else { return }
            eventsCompletion = nil
            await MainActor.run { completion() }
        }
    }

    static func stagingURL(for url: URL) -> URL {
        let name = SHA256.hash(data: Data(url.absoluteString.utf8)).map { String(format: "%02x", $0) }.joined()
        return stagingDirectory.appendingPathComponent(name)
    }

    fileprivate static var stagingDirectory: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Gemmbeddings/downloads", isDirectory: true)
    }

    fileprivate static func url(of task: URLSessionTask) -> URL? {
        task.originalRequest?.url ?? task.taskDescription.flatMap(URL.init(string:))
    }

    private static func deliver(_ staged: URL) throws -> URL {
        let copy = stagingDirectory.appendingPathComponent("\(UUID().uuidString).tmp")
        do {
            try FileManager.default.linkItem(at: staged, to: copy)
        } catch {
            try FileManager.default.copyItem(at: staged, to: copy)
        }
        return copy
    }
}

private final class Delegate: NSObject, URLSessionDownloadDelegate, Sendable {
    private let sink: AsyncStream<BackgroundDownloader.Event>.Continuation

    init(sink: AsyncStream<BackgroundDownloader.Event>.Continuation) {
        self.sink = sink
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let url = BackgroundDownloader.url(of: downloadTask) else { return }
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        do {
            guard (200...299).contains(status) else {
                throw GemmbeddingsError.downloadFailed("\(url.lastPathComponent): HTTP \(status)")
            }
            let manager = FileManager.default
            let staged = BackgroundDownloader.stagingURL(for: url)
            try manager.createDirectory(at: BackgroundDownloader.stagingDirectory, withIntermediateDirectories: true)
            if manager.fileExists(atPath: staged.path) { try manager.removeItem(at: staged) }
            try manager.moveItem(at: location, to: staged)
        } catch {
            sink.yield(.failed(downloadTask.taskIdentifier, error))
        }
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        guard let url = BackgroundDownloader.url(of: downloadTask) else { return }
        sink.yield(.progress(url, totalBytesWritten))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        guard let url = BackgroundDownloader.url(of: task) else { return }
        let resume = (error as? NSError)?.userInfo[NSURLSessionDownloadTaskResumeData] as? Data
        sink.yield(.completed(task.taskIdentifier, url, resume, error))
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        sink.yield(.eventsFinished)
    }
}
