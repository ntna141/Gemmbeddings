import CryptoKit
import Foundation
import Synchronization

@available(iOS 18, macOS 15, *)
final class BackgroundDownloader: NSObject, URLSessionDownloadDelegate, Sendable {
    static let shared = BackgroundDownloader()
    static let identifier = ModelStore.backgroundSessionIdentifier

    private struct State {
        var session: URLSession?
        var active: Set<URL> = []
        var waiting: [URL: [CheckedContinuation<URL, any Error>]] = [:]
        var progress: [URL: @Sendable (Int64) -> Void] = [:]
        var resumeData: [URL: Data] = [:]
        var failures: [Int: any Error] = [:]
        var eventsCompletion: (@Sendable () -> Void)?
    }

    private let state = Mutex(State())

    private var session: URLSession {
        state.withLock { state in
            if let session = state.session { return session }
            let configuration = URLSessionConfiguration.background(withIdentifier: Self.identifier)
            configuration.isDiscretionary = false
            configuration.sessionSendsLaunchEvents = true
            let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
            state.session = session
            return session
        }
    }

    func file(at url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws -> URL {
        let session = session
        let tasks = await session.allTasks
        let staged = Self.stagingURL(for: url)
        return try await withCheckedThrowingContinuation { continuation in
            let task: URLSessionTask? = state.withLock { state in
                if FileManager.default.fileExists(atPath: staged.path) {
                    continuation.resume(returning: staged)
                    return nil
                }
                state.waiting[url, default: []].append(continuation)
                state.progress[url] = progress
                if state.active.contains(url) { return nil }
                state.active.insert(url)
                if let running = tasks.first(where: {
                    $0.originalRequest?.url == url && ($0.state == .running || $0.state == .suspended)
                }) {
                    return running
                }
                if let data = state.resumeData.removeValue(forKey: url) {
                    return session.downloadTask(withResumeData: data)
                }
                return session.downloadTask(with: url)
            }
            task?.resume()
        }
    }

    func handleEvents(forSession identifier: String, completionHandler: @escaping @Sendable () -> Void) -> Bool {
        guard identifier == Self.identifier else { return false }
        state.withLock { $0.eventsCompletion = completionHandler }
        _ = session
        return true
    }

    static func stagingURL(for url: URL) -> URL {
        let name = SHA256.hash(data: Data(url.absoluteString.utf8)).map { String(format: "%02x", $0) }.joined()
        return stagingDirectory.appendingPathComponent(name)
    }

    private static var stagingDirectory: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Gemmbeddings/downloads", isDirectory: true)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let url = downloadTask.originalRequest?.url else { return }
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        do {
            guard status == 200 else {
                throw GemmbeddingsError.downloadFailed("\(url.lastPathComponent): HTTP \(status)")
            }
            let manager = FileManager.default
            let staged = Self.stagingURL(for: url)
            try manager.createDirectory(at: Self.stagingDirectory, withIntermediateDirectories: true)
            if manager.fileExists(atPath: staged.path) { try manager.removeItem(at: staged) }
            try manager.moveItem(at: location, to: staged)
        } catch {
            state.withLock { $0.failures[downloadTask.taskIdentifier] = error }
        }
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        guard let url = downloadTask.originalRequest?.url else { return }
        state.withLock { $0.progress[url] }?(totalBytesWritten)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        guard let url = task.originalRequest?.url else { return }
        let (continuations, failure) = state.withLock { state in
            state.active.remove(url)
            state.progress[url] = nil
            if let data = (error as? NSError)?.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
                state.resumeData[url] = data
            }
            return (state.waiting.removeValue(forKey: url) ?? [], state.failures.removeValue(forKey: task.taskIdentifier))
        }
        let staged = Self.stagingURL(for: url)
        let result: Result<URL, any Error> =
            if let failure = failure ?? error.map({ GemmbeddingsError.downloadFailed("\(url.lastPathComponent): \($0.localizedDescription)") }) {
                .failure(failure)
            } else if FileManager.default.fileExists(atPath: staged.path) {
                .success(staged)
            } else {
                .failure(GemmbeddingsError.downloadFailed("\(url.lastPathComponent): no file"))
            }
        for continuation in continuations { continuation.resume(with: result) }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        guard let completion = state.withLock({ state in defer { state.eventsCompletion = nil }; return state.eventsCompletion })
        else { return }
        DispatchQueue.main.async { completion() }
    }
}
