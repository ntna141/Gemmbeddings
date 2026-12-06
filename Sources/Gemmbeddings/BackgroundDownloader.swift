import Foundation

actor BackgroundDownloader {
    static let shared = BackgroundDownloader()
    static let identifier = ModelStore.backgroundSessionIdentifier

    enum Event: Sendable {
        case failed(Int, any Error)
        case progress(Int, Int64)
        case completed(Int, URL, Data?, (any Error)?)
        case eventsFinished
    }

    private struct Download {
        let url: URL
        var task: URLSessionTask
        var waiters: [UUID: CheckedContinuation<URL, any Error>]
        var progress: [UUID: @Sendable (Int64) async -> Void]
    }

    private let delegate: Delegate
    private var session: URLSession?
    private var downloads: [Int: Download] = [:]
    private var byURL: [URL: Int] = [:]
    private var finished: [URL: URL] = [:]
    private var cancelled: Set<Int> = []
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

    func file(
        at url: URL, headers: [String: String] = [:], progress handler: @escaping @Sendable (Int64) async -> Void
    ) async throws -> URL {
        try Task.checkCancellation()
        if let staged = claimFinished(for: url) {
            return try Self.deliver(staged, count: 1)[0]
        }
        let id = UUID()
        let session = ensureSession()
        let existing = await session.allTasks
        try Task.checkCancellation()
        if let staged = claimFinished(for: url) {
            return try Self.deliver(staged, count: 1)[0]
        }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if let taskID = byURL[url], var download = downloads[taskID] {
                    download.waiters[id] = continuation
                    download.progress[id] = handler
                    downloads[taskID] = download
                    return
                }
                let task: URLSessionTask
                if let running = existing.first(where: {
                    Self.url(of: $0) == url && ($0.state == .running || $0.state == .suspended)
                        && downloads[$0.taskIdentifier] == nil
                }) {
                    task = running
                } else if let data = resumeData.removeValue(forKey: url) {
                    task = session.downloadTask(withResumeData: data)
                } else if headers.isEmpty {
                    task = session.downloadTask(with: url)
                } else {
                    var request = URLRequest(url: url)
                    for (field, value) in headers {
                        request.setValue(value, forHTTPHeaderField: field)
                    }
                    task = session.downloadTask(with: request)
                }
                task.taskDescription = url.absoluteString
                let taskID = task.taskIdentifier
                downloads[taskID] = Download(url: url, task: task, waiters: [id: continuation], progress: [id: handler])
                byURL[url] = taskID
                task.resume()
            }
        } onCancel: {
            Task { await self.cancel(id: id, for: url) }
        }
    }

    private func claimFinished(for url: URL) -> URL? {
        guard let staged = finished.removeValue(forKey: url),
              FileManager.default.fileExists(atPath: staged.path)
        else { return nil }
        return staged
    }

    private func cancel(id: UUID, for url: URL) {
        guard let taskID = byURL[url], var download = downloads[taskID],
              let continuation = download.waiters.removeValue(forKey: id)
        else { return }
        download.progress.removeValue(forKey: id)
        if download.waiters.isEmpty {
            downloads.removeValue(forKey: taskID)
            byURL.removeValue(forKey: url)
            cancelled.insert(taskID)
            download.task.cancel()
        } else {
            downloads[taskID] = download
        }
        continuation.resume(throwing: CancellationError())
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

    func handle(_ event: Event) async {
        switch event {
        case .failed(let taskID, let error):
            failures[taskID] = error
        case .progress(let taskID, let bytes):
            guard let handlers = downloads[taskID]?.progress.values else { return }
            for handler in handlers {
                await handler(bytes)
            }
        case .completed(let taskID, let url, let resume, let error):
            let wasCancelled = cancelled.remove(taskID) != nil
            let failure = failures.removeValue(forKey: taskID)
            let staged = Self.stagingURL(taskID: taskID)
            guard let download = downloads.removeValue(forKey: taskID) else {
                if !wasCancelled, failure == nil, error == nil, byURL[url] == nil,
                   FileManager.default.fileExists(atPath: staged.path) {
                    if let previous = finished.updateValue(staged, forKey: url), previous != staged {
                        try? FileManager.default.removeItem(at: previous)
                    }
                    return
                }
                if let resume, byURL[url] == nil {
                    resumeData[url] = resume
                }
                try? FileManager.default.removeItem(at: staged)
                return
            }
            if byURL[download.url] == taskID {
                byURL.removeValue(forKey: download.url)
            }
            if let resume {
                resumeData[download.url] = resume
            }
            let waiters = Array(download.waiters.values)
            do {
                if let error = failure ?? error.map({ GemmbeddingsError.downloadFailed("\(url.lastPathComponent): \($0.localizedDescription)") }) {
                    throw error
                }
                guard FileManager.default.fileExists(atPath: staged.path) else {
                    throw GemmbeddingsError.downloadFailed("\(url.lastPathComponent): no file")
                }
                let files = try Self.deliver(staged, count: waiters.count)
                for (waiter, file) in zip(waiters, files) {
                    waiter.resume(returning: file)
                }
            } catch {
                try? FileManager.default.removeItem(at: staged)
                for waiter in waiters {
                    waiter.resume(throwing: error)
                }
            }
        case .eventsFinished:
            guard let completion = eventsCompletion else { return }
            eventsCompletion = nil
            await MainActor.run { completion() }
        }
    }

    static func stagingURL(taskID: Int) -> URL {
        stagingDirectory.appendingPathComponent("\(taskID).part")
    }

    fileprivate static var stagingDirectory: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Gemmbeddings/downloads", isDirectory: true)
    }

    fileprivate static func url(of task: URLSessionTask) -> URL? {
        task.originalRequest?.url ?? task.taskDescription.flatMap(URL.init(string:))
    }

    static func deliver(_ staged: URL, count: Int) throws -> [URL] {
        let manager = FileManager.default
        let directory = staged.deletingLastPathComponent()
        var delivered: [URL] = []
        do {
            for index in 0..<count {
                let target = directory.appendingPathComponent("\(UUID().uuidString).tmp")
                if index == count - 1 {
                    try manager.moveItem(at: staged, to: target)
                } else {
                    do {
                        try manager.linkItem(at: staged, to: target)
                    } catch {
                        try manager.copyItem(at: staged, to: target)
                    }
                }
                delivered.append(target)
            }
            return delivered
        } catch {
            for file in delivered {
                try? manager.removeItem(at: file)
            }
            throw error
        }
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
            let staged = BackgroundDownloader.stagingURL(taskID: downloadTask.taskIdentifier)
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
        sink.yield(.progress(downloadTask.taskIdentifier, totalBytesWritten))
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
