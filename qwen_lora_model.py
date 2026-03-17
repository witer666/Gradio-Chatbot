from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

class QwenLoraFineTuningModel:
    def __init__(self):
        pass
    def generate(self, message, max_tokens=512):
        response = "您好！因服务器内存不足，暂时无法完成模型计算，默认返回提示语。"
        return response
        model_path = './models/qwen/Qwen2.5-7B-Instruct'
        lora_path = './loras/Qwen2.5-7B-Instruct'

        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype=torch.bfloat16)

        # 加载lora权重
        model = PeftModel.from_pretrained(model, model_id=lora_path, config=config)

        prompt = message
        messages = [
            {"role": "system", "content": "你现在是一个知识丰富才学八斗的教授"},
            {"role": "user", "content": prompt}
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        model_inputs = tokenizer([text], return_tensors="pt").to('cuda')

        generated_ids = model.generate(
            model_inputs.input_ids,
            max_new_tokens=max_tokens
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response