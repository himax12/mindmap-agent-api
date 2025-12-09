# MindMap Agent Backend

Agentic AI backend for the MindMap Engine using LangGraph.

## Features

- 🧠 **AI-Powered Generation**: Generate mind maps from natural language prompts
- 🔄 **Smart Expansion**: Expand specific nodes with more detail
- ✏️ **Intelligent Modification**: Modify mind maps using natural language instructions
- 💬 **Conversational Interface**: Chat-based interaction for iterative improvements

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    LangGraph Agent                       │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌─────────┐    ┌──────────┐    ┌─────────────────┐    │
│  │ Analyze │───▶│  Route   │───▶│ Generate/Expand │    │
│  │ Request │    │  Action  │    │ /Modify Node    │    │
│  └─────────┘    └──────────┘    └────────┬────────┘    │
│                                           │             │
│                                           ▼             │
│                                    ┌──────────┐        │
│                                    │ Explain  │        │
│                                    └──────────┘        │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Setup

### 1. Create Virtual Environment

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your API key
# OPENAI_API_KEY=sk-your-key-here
# OR
# ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### 4. Run the Server

```bash
python main.py
# or
uvicorn main:app --reload --port 8000
```

## API Endpoints

### Health Check

```
GET /health
```

### Generate Mind Map

```
POST /api/generate
{
  "prompt": "Create a mind map about machine learning",
  "current_markdown": null
}
```

### Expand Node

```
POST /api/expand
{
  "node_text": "Neural Networks",
  "current_markdown": "# Machine Learning\n\n## Neural Networks\n- Deep Learning",
  "depth": 2
}
```

### Modify Mind Map

```
POST /api/modify
{
  "instruction": "Add a section about reinforcement learning",
  "current_markdown": "# Machine Learning\n\n## Supervised Learning\n- Classification"
}
```

### Chat Interface

```
POST /api/chat
{
  "message": "Add more details about Python frameworks",
  "current_markdown": "# Web Development\n\n## Python\n- Django\n- Flask"
}
```

### Templates

```
GET /api/templates
GET /api/templates/{template_id}
```

## LangGraph Agent Flow

1. **Analyze Request**: Determine user intent (generate/expand/modify)
2. **Route Action**: Direct to appropriate handler
3. **Execute Action**: Call LLM with specialized prompt
4. **Generate Explanation**: Provide context and suggestions

## Environment Variables

| Variable            | Description       | Required              |
| ------------------- | ----------------- | --------------------- |
| `OPENAI_API_KEY`    | OpenAI API key    | Yes\*                 |
| `ANTHROPIC_API_KEY` | Anthropic API key | Yes\*                 |
| `HOST`              | Server host       | No (default: 0.0.0.0) |
| `PORT`              | Server port       | No (default: 8000)    |

\*At least one API key is required

## Development

### Run with auto-reload

```bash
uvicorn main:app --reload --port 8000
```

### Test the API

```bash
# Health check
curl http://localhost:8000/health

# Generate mind map
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Create a mind map about Python programming"}'
```

## Deployment

### Docker (Coming Soon)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Railway / Render

1. Connect your repository
2. Set environment variables (API keys)
3. Set start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
