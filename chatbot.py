from tkinter import Label

import gradio as gr
#from qwen_lora_model import QwenLoraFineTuningModel
def call_qwen_lora_fine_tuning_model(message, history, max_tokens):
    #model = QwenLoraFineTuningModel()
    #response = model.generate(message, max_tokens=max_tokens)
    response = "您好！因服务器内存不足，暂时无法完成模型计算，默认返回提示语。"
    output = [
        {"role": "user", "content": [{"type": "text", "text": f"{message}"}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"{response}"}]}
    ]
    history = history + output
    return history

def call_chatbot_clear(chatbot):
    chatbot.clear()
    return chatbot
def call_chatbot_undo(chatbot):
    if len(chatbot) >= 2:
        chatbot.pop()
        chatbot.pop()
    return chatbot

def vote(data: gr.LikeData):
    print(data)

with gr.Blocks() as app:
    gr.Label("Qwen2.5-LoRA微调模型", show_label=False, container=False)
    chatbot = gr.Chatbot(placeholder="<strong>Qwen2.5-LoRA 微调模型，高效轻量化适配，快速实现模型定制化优化</strong>")
    chatbot.like(vote, None, None)
    prompt = gr.Textbox(placeholder="Please enter a message", label="Prompt")
    max_token = gr.Slider(value=512, minimum=512, maximum=2048, step=128, label="Max Token", render=True)
    btn_send = gr.Button("发送", variant="primary")
    btn_send.click(fn=call_qwen_lora_fine_tuning_model, inputs=[prompt, chatbot, max_token], outputs=[chatbot])
    with gr.Row():
        clear_button = gr.Button("Clear")
        undo_button = gr.Button("Undo")
        retry_button = gr.Button("Retry")
    clear_button.click(fn=call_chatbot_clear, inputs=chatbot, outputs=[chatbot])
    undo_button.click(fn=call_chatbot_undo, inputs=chatbot, outputs=[chatbot])
    retry_button.click(fn=call_qwen_lora_fine_tuning_model, inputs=[prompt, chatbot, max_token], outputs=[chatbot])
    with gr.Row():
        gr.Examples([["你是谁？", 512], ["什么是三原色？", 512], ["我们如何减少空气污染？", 512]], inputs=[prompt, max_token])
app.launch()