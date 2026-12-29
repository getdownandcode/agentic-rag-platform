# Local English semantic encoder

Unmodified model weights and WordPiece vocabulary from
[minishlab/potion-base-2M](https://huggingface.co/minishlab/potion-base-2M/tree/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da),
revision `389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da`. The upstream model card
declares MIT; see LICENSE. The 2M-parameter Model2Vec encoder was distilled from
BAAI/bge-base-en-v1.5. The server computes normalized 64-dimensional vectors
locally; no user text or queries are sent out for embedding. These are pretrained
word/subword embeddings, not a synonym table and not the answering model.

SHA-256:
- model.safetensors: f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8
- vocab.txt: 1394523a67ddd404a825428018c0582a6998bcfa044ecbcbf1f4d71adb94c61c

This small English retrieval model is not multilingual and mean pooling is
insensitive to word order. Hybrid keyword matching retains exact identifiers.
