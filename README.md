# GGUF Model Header Inspector for VS Code

Inspect local `*.gguf` model files right in VS Code without loading gigabytes of weights into RAM. This extension reads only a bounded slice from the start of the file, parses the GGUF v2 or v3 binary header in plain JavaScript, and shows architecture metadata, quantization types, tensor shapes and VRAM estimates. Everything runs offline with no external CLI and no cloud calls.

![GGUF Model Header Inspector showing GGUF v3 metadata, quantization mix, tensor shapes and VRAM estimate](images/screenshot.png)

## What it opens

- GGUF v2 and v3 binary model files (`*.gguf`) of any total size, including multi-GB 7B, 14B and 70B checkpoints.
- Bounded header slice reading: local files open via a fixed-size prefix read (`zovoGguf.maxHeaderMB`, default 16 MB) so tensor weight payloads are never read into memory.
- Nothing to install, no `llama.cpp` binary required, nothing uploaded.

## The free part

- Header and architecture summary: magic check, GGUF version, tensor count, KV metadata count, architecture, context length, embedding size, block count, attention heads and file type.
- Quantization breakdown: groups tensors by GGML type (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`, `IQ4_XS` and more) with parameter share and estimated weight size.
- VRAM estimator: calculates estimated GPU memory for 4K, 8K and 32K context windows using weight size plus KV-cache footprint.
- Metadata and tensor explorer: search and filter key-value pairs (including tokenizer, license and chat template) and inspect tensor names, dimensions, types and byte offsets.
- Header checks: flags missing license metadata, missing chat template, legacy GGUF versions and large unquantized `F32` or `F16` checkpoints.

## The Pro tools, with 1 free try

Pro adds the audit, diff and export steps: generate a Markdown VRAM, quantization, license and chat-template audit for one GGUF file or a folder, compare two GGUF model headers in Markdown to spot quant or architecture differences, or export a Markdown model card and CSV tensor table locally. Your first try of each Pro tool is free. Zovo Pro is USD 19 once, and the team licence is USD 59.

## Why not a hex dump

Opening a 12 GB `.gguf` file in a text editor stalls or crashes the window, and checking its quantization mix or chat template usually means running Python scripts in a terminal. A bounded local inspector shows the header, quantization breakdown and VRAM budget in one click.

## More tools by Zovo

See full docs and install options at [vscode.zovo.one/extensions/zovo-gguf-inspector/](https://vscode.zovo.one/extensions/zovo-gguf-inspector/), browse all Zovo VS Code extensions at [vscode.zovo.one](https://vscode.zovo.one/), or explore [Zovo Pro](https://vscode.zovo.one/pro/).
