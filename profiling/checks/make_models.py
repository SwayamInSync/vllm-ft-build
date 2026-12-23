"""Stand-ins for crash and equality checks: a small random mixture-of-experts model and two random LoRA adapters.
Run with stock's Python. They are never used for benchmarks."""
import json, shutil, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scout")); from paths import CHECK_MODELS, small_model
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
out = CHECK_MODELS; out.mkdir(parents=True, exist_ok=True); base = Path(small_model())
torch.manual_seed(0)
c = Qwen3MoeConfig(vocab_size=49152, hidden_size=512, intermediate_size=1024, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=4, head_dim=64, max_position_embeddings=8192,
                   moe_intermediate_size=512, num_experts=16, num_experts_per_tok=4, decoder_sparse_step=1, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)
m = Qwen3MoeForCausalLM(c).half()
for n, p in m.named_parameters():
    if p.dim() > 1: torch.nn.init.normal_(p, std=.06)
m.save_pretrained(out / "moe")
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"): shutil.copy(base / f, out / "moe" / f)
for a in range(2):
    d = out / f"lora{a}"; d.mkdir(exist_ok=True); w = {}; torch.manual_seed(10 + a)
    for i in range(32):
        for mod, o in (("q_proj", 960), ("v_proj", 320)):
            k = f"base_model.model.model.layers.{i}.self_attn.{mod}."; w[k + "lora_A.weight"] = torch.randn(8, 960) * .05; w[k + "lora_B.weight"] = torch.randn(o, 8) * .05
    save_file(w, d / "adapter_model.safetensors")
    json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "bias": "none", "target_modules": ["q_proj", "v_proj"], "base_model_name_or_path": str(base)}, open(d / "adapter_config.json", "w"))
print("ok")
