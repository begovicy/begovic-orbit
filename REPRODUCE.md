# Reproduction and provenance

## Compile the exact source snapshot

Rust edition 2024, minimum version in manifest 1.86. Recorded compiler: Rust 1.100.0, Windows x86_64 MSVC. With dependencies installed or cached:

    cargo build --release --locked

For a cached environment add --offline. A successful build establishes compilation only. It does not reproduce the 9-second result. The six direct dependencies are recorded in Cargo.toml; transitive versions in Cargo.lock.

## Reproduce the original experiment (archive required)

The original benchmark uses the Clohessy-Wiltshire plant with one-second sample-and-hold control, r in [70,106]^2 m, v in [-0.28,0.28]^2 m/s, and safety margin h = 0.2 + 2*n*norm(r) - norm(v) >= 0 with n = 0.001027 throughout continuous time. The exact pinned ONNX model, dynamics.m and specification.txt must be obtained from the upstream benchmark under its applicable terms.

The recorded final checker is the Resume 17 source. It expects the original sibling folders, previous exact checkpoints, parent proof chain, index, and pilot artifacts. The auditor likewise expects the complete original archive. Restore those files in an isolated workspace under their original relative directory names and place the snapshot in orbit-official-model-screen/orbit-engine-layer9-resume17. Build and execute there with no existing output files. Run structural-audit.py from the workspace root containing orbit-official-model-screen. Existing result files are protected by exclusive creation. Never overwrite the original archive. The full archive is not bundled here; no clean-checkout numerical reproduction is claimed.

## Recorded SHA-256 anchors

| Artifact | SHA-256 |
| :--- | :--- |
| Final Layer 9 result | b2fa273fdbbd5adb3828a3c4fe5aaa3da8252456fe05f92f6522bea4a82c9709 |
| Included structural audit output | 2d0771ace6b55f098afe1948e37ddbe6d77ec91e55bcf6dc34df9dab761c73a6 |
| Final Layer 10 index | 82a1d32c5f9d6b88039a650de92892905456170e38f053b1543a9754ceb46d11 |
| Partial Layer 10 pilot | 17169c4dee2abc97a129ad957cd0c75bba46eb13d14617413dae01cb72579be9 |
| ONNX model | cc46c45e5ee7a0a5df433d31b19089cebe2ae64aeb6a0dc7ec47e51818368bf7 |
| dynamics.m | 3d5faa33665c90578e08949f322d74903349d8b24406423c0009b3d1b97af4e9 |
| specification.txt | 62c48ea2142f3dd32f9507de058ed55fb2f5542ed0a4886951129dfda6cc45be |

A hash identifies a file; it does not replace the file or prove the numerical conclusion. Included audit output is byte-identical to the recorded original. The upstream repository and commit are given in README.md.
