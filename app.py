import gradio as gr
from qwen_lora_model import QwenLoraFineTuningModel
def call_qwen_lora_fine_tuning_model(message, history, max_tokens):
    model = QwenLoraFineTuningModel()
    output = model.generate(message, max_tokens=max_tokens)
    return output
def vote(data: gr.LikeData):
    print(data)
with gr.Blocks() as app:
    chatbot = gr.Chatbot(placeholder="<strong>Qwen2.5-LoRA 微调模型，高效轻量化适配，快速实现模型定制化优化</strong>")
    chatbot.like(vote, None, None)
    gr.ChatInterface(
        title="Qwen2.5-LoRA微调模型",
        submit_btn="发送", undo_btn="撤回", clear_btn="清屏", retry_btn="重试",
        chatbot=chatbot,
        fn=call_qwen_lora_fine_tuning_model,
        additional_inputs=[
            gr.Slider(value=512, minimum=512, maximum=2048, step=128, label="Max Token", render=True), ],
        examples=[
            ["你是谁？", 512], ["什么是三原色？", 512], ["我们如何减少空气污染？", 512]],
        additional_inputs_accordion="参数"
    )
app.launch()