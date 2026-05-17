# Minimal LLM Inference Service

This directory contains a small FastAPI service in `inference.py` that loads
`Qwen/Qwen2.5-0.5B-Instruct` with Transformers and exposes a `/generate`
endpoint.

## Install dependencies

```bash
pip install fastapi uvicorn transformers torch accelerate
```

## Start the service

Run the service from this directory:

```bash
uvicorn inference:app --host 0.0.0.0 --port 8000
```

## Sample request

```bash
curl http://localhost:8000/generate \
  -X POST \
  -H "Content-Type: application/json" \
  -d '{"prompt":"What is capital of China?"}'
```

## Sample response

```json
{"response":"What is capital of China? Capital of China is Beijing. It is the political, economic and cultural center of China. It was established in 1912, when the Republic of China was founded.\n\nThe city has a population of over 20 million people, making it the largest city in China by area. The city has a rich history dating back to ancient times, including the Ming Dynasty and the Qing Dynasty. Today, Beijing is known for its advanced technology, culture, food, fashion, and natural beauty.\n\n"}
```
