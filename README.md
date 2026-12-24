# Gemmbeddings

Efficient plug-and-play on-device multimodal embeddings.

A zero-dependency Swift 6 package that runs [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) through Core ML on Apple Silicon. Text, images, PDF pages, and audio are embedded into the same vector space.

Converted models, sizes, accuracy, and benchmarks are hosted on Hugging Face: [nl1cs/gemmbeddings-text](https://huggingface.co/nl1cs/gemmbeddings-text).

## Requirements

- iOS 18 or macOS 15
- Swift 6.2

## Install

```swift
.package(url: "https://github.com/ntna141/Gemmbeddings", branch: "main")
```

## Quick Start

```swift
import Gemmbeddings

let embedder = try await Embedder.load(for: [.queries, .documents, .images, .audio])

let docs = try await embedder.embeddings([
    .document("Rivers carry sediment downstream.", title: "Rivers"),
    .image(URL(filePath: "photo.png")),
    .audio(URL(filePath: "memo.wav")),
]).vectors()

let query = try await embedder.embed(.query("that article about rivers"))
let matches = Similarity.topK(query: query, in: docs, limit: 3)
```

`Embedder.load(for:)` downloads, verifies, compiles, and warms only the model buckets required by the listed capabilities, caching them in `ModelStore.defaultDirectory`. Models stay lazy-loaded until first use unless `preload: true` is passed.

Text alone is ~253 MB, images add ~315 MB, and audio adds ~173 MB.

## Inputs & Batching

All modalities go through `Input`:

- Text: `.query(_:)`, `.document(_:title:)`, `.text(_:prompt:)`
- Images: `.image(_ url: URL, detail:)`, `.image(_ image: CGImage, detail:)`, `.image(data: Data, detail:)`
- PDFs: `.pdfPage(_ url: URL, page: Int, detail:)`, `Input.pdfPages(of:detail:)`, `embedder.embeddings(pdfAt:detail:)`, `Embedder.pageCount(ofPDFAt:)`
- Audio: `.audio(_ url: URL)`, `.audio(samples:sampleRate:)`
- Interleaved multimodal: `Input([.text("Receipt: "), .imageFile(url)], detail: .standard)`

### Streaming & Per-Item Errors

`embedder.embeddings(_:)` returns an `Embeddings` `AsyncSequence` that overlaps CPU decoding, GPU vision / ANE audio encoding, and packed ANE text inference. Results arrive as they finish (not necessarily in input order):

```swift
for try await item in embedder.embeddings(inputs) {
    switch item.result {
    case .success(let vector):
        save(vector, for: item.index)
    case .failure(let error):
        skip(item.index, error)
    }
}
```

Use `.collect()` for an ordered `[Result<[Float], any Error>]`, or `.vectors()` for `[[Float]]` when you want any per-item error to throw.

### Truncation & Matryoshka Dimensions

- `Truncation.toInstalledSize` (default) truncates to the largest installed text bucket (and caps audio at 30 s).
- `Truncation.toModelMax` targets the full model maximum and throws `.notInstalled` if a larger bucket is needed.
- `Truncation.none` throws `GemmbeddingsError.tooLong(limit:)` instead of truncating text or audio over 30 s.
- Check ahead of time with `try await embedder.tokenCount(of:)` and `try await embedder.willTruncate(_:)`.
- Choose output size via `Configuration(dimensions:)` (`.d768`, `.d512`, `.d256`, `.d128`) or truncate and re-normalize an existing vector with `Dimensions.d256.truncate(vector)`.

### Similarity

Outputs are L2-normalized `[Float]` vectors. `Similarity` provides `Accelerate`-backed helpers:

- `Similarity.cosine(_:_:)` and `Similarity.dot(_:_:)`
- `Similarity.scores(query:against:)`
- `Similarity.topK(query:in:limit:)`

## Custom Lifecycle & Memory Control

Use `ModelStore` and `Embedder.Configuration` when your app manages setup UI, storage, compute units, or memory budgets explicitly:

```swift
let config = Embedder.Configuration(
    dimensions: .d512,
    textComputeUnits: .cpuAndNeuralEngine,
    visionComputeUnits: .cpuAndGPU,
    audioComputeUnits: .cpuAndNeuralEngine,
    maxPreparationMemory: 512 << 20,
    maxLoadedTextModels: 2,
    idleUnload: .seconds(300),
    unloadOnMemoryPressure: true
)

let capabilities: [Capability] = [.queries, .documentsUpTo(500), .imagesUpTo(.standard)]

let bytesNeeded = try await ModelStore.downloadSize(for: capabilities, to: directory)

if !ModelStore.isReady(capabilities, in: directory) {
    try await ModelStore.prepare(capabilities, to: directory, configuration: config) { step in
        switch step {
        case .downloading(let completed, let total):
            updateProgress(step.fraction, completed, total)
        case .preparing:
            showPreparing()
        }
    }
}

let embedder = try await Embedder.load(from: directory, configuration: config)
```

### Manual Load & Unload

Load or evict by `Capability` or by exact `Embedder.Resource` (`.text(tokens:)`, `.vision`, `.audio`):

```swift
try await embedder.load(.queries)
try await embedder.load([.queries, .imagesUpTo(.standard)])
await embedder.unload(.images)
await embedder.unload(resources: [.text(tokens: 512)])
await embedder.unload()

let onDisk = embedder.installedResources
let inMemory = await embedder.loadedResources
```

### Model Storage & Background Downloads

- `ModelStore.isInstalled(_ capabilities:in:)` checks for a verified local model. `ModelStore.isReady(_:in:)` also checks for a pending vision upgrade and the current OS warmup. Pass `from:` when checking a custom source.
- The default vision model combines attention and feed-forward weights during conversion. The first image setup with the original model downloads about 304 MB once. The existing model remains available while the replacement downloads and compiles. Text and audio models stay in place.
- `ModelStore.download(_ capabilities:...)` downloads and compiles without running ANE warmup; `ModelStore.install(_:from:)` verifies and compiles a pre-bundled local folder offline.
- `ModelStore.diskSize(of:in:)` reports actual bytes on disk (deduplicating hard-linked weights across compiled buckets).
- `ModelStore.remove(_:from:)` deletes a component from disk.
- Pass `headers:` (for example `["Authorization": "Bearer ..."]`) to `ModelStore.prepare`, `ModelStore.download`, `ModelStore.downloadSize`, or `Embedder.load(for:)` for private mirrors while keeping background downloads and byte progress.
- Forward background `URLSession` completion events from your `AppDelegate`:

```swift
ModelStore.handleBackgroundEvents(forSession: identifier, completionHandler: completionHandler)
```

## Notes

- PDF page indices in `.pdfPage(_:page:)` are 0-based.
- Audio inputs are resampled to 16 kHz mono and capped at 30 seconds (750 tokens).
- `ModelStore.prepare` tracks the OS version in `.gemmbeddings-prepared` and re-warms Core ML compilation caches automatically after macOS/iOS updates.
- Lifecycle events (loads, unloads, idle/memory-pressure evictions, compiles) are logged with `OSLog` under subsystem `"Gemmbeddings"`.

## Tests

```bash
swift test
```

The suites that require compiled models are skipped unless `GEMMBEDDINGS_MODEL_DIR` points to a model folder. Download tests run when `GEMMBEDDINGS_DOWNLOAD_URL` is set.

## License

Apache 2.0. See `LICENSE` and `NOTICE`.
