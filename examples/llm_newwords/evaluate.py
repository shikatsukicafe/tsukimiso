import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_model_id = "Qwen/Qwen3.5-2B"
adapter_path = "./qwen3.5-2b-customized"

# 1. 学習時と同じ4bit量子化設定を追加（VRAM消費を約6〜8GBに抑える）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# 2. device_map={"": 0} でCPUへのオフロードを防ぎ、すべてGPUに載せる
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map={"": 0},
)

model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

messages = [
    {"role": "user", "content": "Brain flossingって何でしたっけ？"}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
# 3. 入力テンソルも明示的にGPUへ転送
inputs = tokenizer([text], return_tensors="pt").to("cuda")

with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=4096,
        temperature=0.3,
    )

output_ids = generated_ids[0][len(inputs.input_ids[0]):]
print(tokenizer.decode(output_ids, skip_special_tokens=True))
