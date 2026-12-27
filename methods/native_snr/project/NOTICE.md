# Sources and attribution

New algorithm, runtime and analysis implementation: this project's contributors,
2026. The shared-Whisper ZQ implementation is an adaptation of the ideas in
Fang et al., *Zero-Query Adversarial Attack on Black-box Automatic Speech
Recognition Systems* (CCS2024), https://doi.org/10.1145/3658644.3670309 .
It is not author code, not endorsed by the authors, and does not reproduce their
reported experiment without the differences described in `docs/PROTOCOL.md`.

The frozen inputs, model metadata, dependency pins and model acquisition script
come from the user's prior portable UTLSA project, source commit
`73319d81a492f52602d9fb77f94784b0d28e0cd3`,
https://github.com/Myrtles1203/utlsablackbox . Historical reference statistics
come from ModelScope commit`28302c1d100f61c3421559f5fa989641a3ec9a11`;
see `reference_results/PROVENANCE.json` for source and distributed hashes.

LibriSpeech data are CC BY4.0; original attribution/license files are preserved
in `data/source_provenance/`. TTS target construction and input identities are
in the frozen manifests. Model weights are not distributed. Whisper metadata
and tokenizer resources retain the upstream OpenAI/HuggingFace provenance;
downloaded weights are subject to their own upstream terms. No third-party
audio or model resource is relicensed by this package.
