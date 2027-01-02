from transformers import AutoTokenizer

teacher = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
student = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

text = "My battery is at 40% and the charging station is 190 km away."

for name, tok in [("teacher", teacher), ("student", student)]:
    ids = tok.encode(text, add_special_tokens=False)
    pieces = [tok.decode([i]) for i in ids]
    print(name, "knows", len(tok), "pieces")
    print(len(ids), pieces)
