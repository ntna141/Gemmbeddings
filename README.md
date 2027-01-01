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

Text alone is ~258 MB (253 MB for queries + 512-token documents), images add ~168 MB, and audio adds ~173 MB.

## Benchmarks

All three modalities run on the Apple Neural Engine (foreground and iOS background match bit-for-bit, `maxDiff = 0`, worst cosine ≥ 0.9980 against fp32 across all tested text, image, and audio fixtures).

### iPhone 13 (A15, Neural Engine)

| Model | Foreground | iOS Background | RAM | Cached Load |
|---|---:|---:|---:|---:|
| Text 64 tokens (`pal6`) | 4.2 ms | 9.8 ms | 12 MB | 146 ms |
| Text 288 tokens (`pal6`) | 15.4 ms | 27.9 ms | 13 MB | 143 ms |
| Text 512 tokens (`pal6`) | 27.1 ms | 38.2 ms | 15 MB | 146 ms |
| Vision 70 tokens (`w8`) | 32.7 ms | 45.9 ms | 14 MB | 130 ms |
| Vision 140 tokens (`w8`) | 120.3 ms | 129.9 ms | 20 MB | 137 ms |
| Vision 280 tokens (`w8`) | 355.9 ms | 363.8 ms | 29 MB | 130 ms |

### M5 Mac (Neural Engine, through `Embedder`)

| Input | Median |
|---|---:|
| Search query (64 tokens) | 2.25 ms |
| 512-token document | 18.0 ms |
| 1152-token document | 63.1 ms |
| Image (70 / 140 / 280 / 560 / 1120 tokens) | 24 / 90 / 268 / 900 / 5,200 ms |
| 30 s audio clip | 96 ms (76 ms/clip in 6-clip batches) |

## Inputs & Batching

All modalities go through `Input`:

- Text: `.query(_:)`, `.document(_:title:)`, `.text(_:prompt:)`
- Images: `.image(_ url: URL, detail:)`, `.image(_ image: CGImage, detail:)`, `.image(data: Data, detail:)`
- PDFs: `.pdfPage(_ url: URL, page: Int, detail:)`, `Input.pdfPages(of:detail:)`, `embedder.embeddings(pdfAt:detail:)`, `Embedder.pageCount(ofPDFAt:)`
- Audio: `.audio(_ url: URL)`, `.audio(samples:sampleRate:)`
- Interleaved multimodal: `Input([.text("Receipt: "), .imageFile(url)], detail: .standard)`

### Streaming & Per-Item Errors

`embedder.embeddings(_:)` returns an `Embeddings` `AsyncSequence` that overlaps CPU decoding, ANE vision / audio encoding, and packed ANE text inference. Results arrive as they finish (not necessarily in input order):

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

By default, Gemmbeddings unloads models after 60 idle seconds. Set `idleUnload: nil` to disable the timer. On a memory warning or critical memory pressure, Gemmbeddings unloads idle models immediately. If a load or embedding request is active, it waits for the last request to finish. Set `unloadOnMemoryPressure: false` to disable this behavior. Files stay on disk. The next request reloads the models it needs.

Use `ModelStore` and `Embedder.Configuration` when your app manages setup UI, storage, compute units, or memory budgets explicitly:

```swift
let config = Embedder.Configuration(
    dimensions: .d512,
    textComputeUnits: .cpuAndNeuralEngine,
    visionComputeUnits: .cpuAndNeuralEngine,
    audioComputeUnits: .cpuAndNeuralEngine,
    maxPreparationMemory: 512 << 20,
    maxLoadedTextModels: 2,
    maxLoadedVisionModels: 1,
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

For offline startup or iOS background tasks where you only want to run if models are already installed (without triggering downloads):

```swift
if let embedder = try await Embedder.loadIfInstalled(for: [.queries, .documentsUpTo(500)], in: directory, configuration: config) {
    let hasImages = embedder.isInstalled(.imagesUpTo(.standard))
    _ = hasImages
}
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

- `ModelStore.isInstalled(_ capabilities:in:)` checks for a verified local model. `ModelStore.isReady(_:in:)` also checks for pending default-source model upgrades and the current OS warmup. Pass `from:` when checking a custom source.
- Text and vision both split into per-size packages sharing one `weight.bin` each (`format: 2`), so `[.imagesUpTo(.standard)]` only downloads, compiles, and warms the 70 / 140 / 280 token vision buckets, and `.auto` detail automatically caps to the largest installed vision budget.
- Upgrading from earlier default models stages and compiles the replacement before swapping it in, keeping the existing model working if an update fails offline.
- All three modalities default to `.cpuAndNeuralEngine`, so text, image, and audio embedding work in iOS background tasks as well as the foreground.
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
