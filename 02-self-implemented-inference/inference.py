from typing import Iterator

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 500

app = FastAPI()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()


class GenerateRequest(BaseModel):
    prompt: str

def stream_generate_text(prompt: str) -> Iterator[str]:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    past_key_values = None
    next_input_ids = input_ids

    with torch.inference_mode():
        for _ in range(MAX_NEW_TOKENS):
            outputs = model(
                input_ids=next_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values

            # Get logits of the new generated token
            next_token_logits = outputs.logits[:, -1, :]

            # Simply greedily pick the token with highest score
            next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            next_attention_mask = torch.ones(
                size=(attention_mask.shape[0], 1),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat(tensors=[attention_mask, next_attention_mask], dim=-1)

            if next_token_id.item() == tokenizer.eos_token_id:
                break

            next_input_ids = next_token_id

            yield tokenizer.decode(next_token_id[0], skip_special_tokens=True)

@app.post("/generate_stream")
def generate_stream(request: GenerateRequest):
    return StreamingResponse(
        stream_generate_text(request.prompt),
        media_type="text/plain",
    )