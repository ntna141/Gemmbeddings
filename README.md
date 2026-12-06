# Gemmbeddings

Efficient plug and play on device multimodal embeddings.

A Swift package that runs [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) through Core ML on the Apple Neural Engine. Text, images, PDF pages and audio are embedded into the same space.

The converted models, their sizes, accuracy and speed are on Hugging Face: [nl1cs/gemmbeddings-text](https://huggingface.co/nl1cs/gemmbeddings-text).

## Requirements

- iOS 18 or macOS 15
- Swift 6.2

## Install

```swift
.package(url: "https://github.com/ntna141/Gemmbeddings", branch: "main")
```

## Use

```swift
import Gemmbeddings

let embedder = try await Embedder.load(for: [.queries, .documents, .images, .audio])

let query = try await embedder.embed(.query("that article about rivers"))
let document = try await embedder.embed(.document("Rivers carry sediment downstream.", title: "Rivers"))
let picture = try await embedder.embed(.image(URL(filePath: "photo.png")))
let clip = try await embedder.embed(.audio(URL(filePath: "memo.wav")))
```

`Embedder.load(for:)` downloads, compiles, and warms only the parts the listed capabilities need. Text alone is 253 MB, images add 315 MB and audio adds 173 MB.

### Custom lifecycle

Use `ModelStore` and `Embedder.Configuration` to control where models are stored, download progress, compute units, and when models stay in memory:

```swift
let config = Embedder.Configuration(
    dimensions: .d512,
    idleUnload: .seconds(300)
)

try await ModelStore.prepare(
    [.queries, .documentsUpTo(500), .imagesUpTo(.standard)],
    from: ModelStore.defaultSource,
    to: directory,
    configuration: config
) { step in
    switch step {
    case .downloading(let completed, let total):
        print(step.fraction, completed, total)
    case .preparing:
        print("preparing")
    }
}

let embedder = try await Embedder.load(from: directory, configuration: config)
try await embedder.load(.queries)
await embedder.unload(.images)
```

## Tests

```bash
swift test
```

The suites that need the models are skipped unless `GEMMBEDDINGS_MODEL_DIR` points to a folder that holds them. The download tests run when `GEMMBEDDINGS_DOWNLOAD_URL` is set.

## License

Apache 2.0. See `LICENSE` and `NOTICE`.
