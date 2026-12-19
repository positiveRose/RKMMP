"""Local E5 inference. Transformer and Torch imports are optional for BM25."""
from pathlib import Path

MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"


class E5:
    model_id = MODEL_ID
    revision = REVISION
    dimension = 384

    def __init__(self, path, device="cpu", batch_size=16):
        path = Path(path)
        if path.name != self.revision or not (path / "model.safetensors").is_file():
            raise ValueError(f"Требуется локальный снимок E5 {self.revision} с model.safetensors")
        if batch_size < 1:
            raise ValueError("Размер пакета должен быть положительным")
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                        trust_remote_code=False, use_fast=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
                                              trust_remote_code=False, use_safetensors=True).to(device).eval()
        if self.model.config.hidden_size != self.dimension:
            raise ValueError("Ожидалась размерность E5 384")
        self.torch = torch
        self.device = device
        self.batch_size = batch_size

    def offsets(self, text):
        return self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                              truncation=False, verbose=False)["offset_mapping"]

    def encode(self, texts, role):
        import numpy as np

        if role not in ("query", "passage") or any(not item.strip() for item in texts):
            raise ValueError("E5 ожидает непустой текст и роль query или passage")
        batches = []
        torch = self.torch
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                inputs = [f"{role}: {text}" for text in texts[start:start + self.batch_size]]
                encoded = self.tokenizer(inputs, padding=True, truncation=False, return_tensors="pt",
                                         verbose=False)
                if encoded.input_ids.shape[1] > 512:
                    raise ValueError("E5: вход превышает 512 токенов с префиксом и специальными токенами")
                encoded = encoded.to(self.device)
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded.attention_mask.unsqueeze(-1).bool()
                pooled = hidden.masked_fill(~mask, 0).float().sum(dim=1) / mask.sum(dim=1)
                batches.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(batches) if batches else np.empty((0, self.dimension), dtype=np.float32)
