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

let hosted = URL(string: "https://huggingface.co/nl1cs/gemmbeddings-text/resolve/main")!
let directory = URL.applicationSupportDirectory.appending(path: "Gemmbeddings")

try await ModelStore.setUp([.queries, .documents, .images, .audio], from: hosted, to: directory)
let embedder = try await Embedder.load(from: directory)

let query = try await embedder.embed(.query("that article about rivers"))
let document = try await embedder.embed(.document("Rivers carry sediment downstream.", title: "Rivers"))
let picture = try await embedder.embed(.image(URL(filePath: "photo.png")))
let clip = try await embedder.embed(.audio(URL(filePath: "memo.wav")))
```

`ModelStore.setUp` downloads only the parts the listed capabilities need. Text alone is 253 MB, images add 315 MB and audio adds 173 MB.

## Tests

```bash
swift test
```

The suites that need the models are skipped unless `GEMMBEDDINGS_MODEL_DIR` points to a folder that holds them. The download tests run when `GEMMBEDDINGS_DOWNLOAD_URL` is set.

## License

Apache 2.0. See `LICENSE` and `NOTICE`.
