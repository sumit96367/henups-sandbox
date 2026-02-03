# 🚀 HENU LLM Sandbox

**Secure Local LLM Runtime for HENU OS**

A Docker-based sandboxed environment for running local Large Language Models with strict security controls.

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Docker](https://img.shields.io/badge/docker-ready-brightgreen)

---

## ✨ Features

### 🔒 Security First
- **Non-root container** - No root access exposed
- **Read-only filesystem** - Immutable container state
- **Seccomp profiles** - Syscall filtering
- **AppArmor support** - Mandatory access controls
- **No host filesystem access** - Complete isolation
- **Network whitelist** - Controlled connectivity

### 🎮 Multi-Runtime Support

| Runtime | Purpose | Best For |
|---------|---------|----------|
| **Ollama** | Easy local models | Quick setup, most models |
| **vLLM** | High-performance serving | Production, high throughput |
| **Transformers** | Custom HuggingFace models | Full control, custom models |

### 📊 Resource Management
- GPU quota enforcement
- RAM/CPU limits
- Auto-kill on abuse
- Rate limiting per user
- Token quotas

---

## 📁 Project Structure

```
henu-llm-sandbox/
├── Dockerfile              # Secure container definition
├── docker-compose.yml      # Multi-service orchestration
├── requirements.txt        # Python dependencies
├── supervisor.py           # Service manager
├── seccomp-profile.json    # Syscall whitelist
│
├── api/
│   └── server.py           # FastAPI gateway (OpenAI-compatible)
│
├── core/
│   ├── model_manager.py    # Model lifecycle management
│   └── gpu_controller.py   # GPU resource controller
│
├── runtimes/
│   ├── ollama.py           # Ollama adapter
│   ├── vllm.py             # vLLM adapter
│   └── hf.py               # HuggingFace adapter
│
├── security/
│   ├── limiter.py          # Rate limiting
│   └── watchdog.py         # Abuse detection
│
└── models/                 # Model storage (persistent volume)
```

---

## 🚀 Quick Start

### Prerequisites
- Docker 20.10+
- Docker Compose 2.0+
- NVIDIA Docker runtime (for GPU support)
- 16GB+ RAM recommended

### 1. Clone and Configure

```bash
cd henu-llm-sandbox
cp .env.example .env
# Edit .env with your settings
```

### 2. Build and Run

```bash
# Build the container
docker-compose build

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f
```

### 3. Test the API

```bash
# Health check
curl http://localhost:8000/health

# List models
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer your-api-key"

# Chat completion
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7
  }'
```

---

## 📡 API Reference

### OpenAI-Compatible Endpoints

The API is fully compatible with OpenAI's API format.

#### Chat Completions
```
POST /v1/chat/completions
```

**Request:**
```json
{
  "model": "llama3.2",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  "temperature": 0.7,
  "max_tokens": 1024,
  "stream": false
}
```

**Response:**
```json
{
  "id": "chatcmpl-1234567890",
  "model": "llama3.2",
  "created": 1704067200,
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Hello! How can I help you today?"
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 20,
    "completion_tokens": 10,
    "total_tokens": 30
  }
}
```

#### List Models
```
GET /v1/models
```

#### Load Model
```
POST /v1/models/{model_id}/load
```

#### Unload Model
```
POST /v1/models/{model_id}/unload
```

#### System Status
```
GET /status
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SANDBOX_MODE` | `production` | Mode: production/development |
| `API_KEY_REQUIRED` | `true` | Require API key authentication |
| `RATE_LIMIT_RPM` | `60` | Requests per minute limit |
| `MAX_GPU_MEMORY_GB` | `8` | GPU memory quota |
| `MAX_MODELS_LOADED` | `2` | Max concurrent loaded models |
| `LOG_LEVEL` | `INFO` | Logging level |

### Resource Limits

Configure in `docker-compose.yml`:
```yaml
deploy:
  resources:
    limits:
      cpus: '4'
      memory: 16G
    reservations:
      cpus: '2'
      memory: 8G
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

---

## 🔒 Security Model

### Container Security
- **Non-root user**: All processes run as `henu` (UID 1000)
- **Read-only filesystem**: Only `/tmp`, `/run`, and `/sandbox/models` are writable
- **No new privileges**: Prevents privilege escalation
- **Dropped capabilities**: Only `NET_BIND_SERVICE` retained

### Network Security
- Internal bridge network with isolation
- No direct host network access
- Configurable network whitelist

### Monitoring
- **Watchdog**: Detects and blocks abusive patterns
- **Rate Limiter**: Per-user request and token limits
- **Auto-kill**: Terminates runaway processes

---

## 🐛 Troubleshooting

### No GPU detected
```bash
# Check NVIDIA Docker runtime
docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi
```

### Model loading fails
```bash
# Check GPU memory
docker-compose exec llm-sandbox nvidia-smi

# View detailed logs
docker-compose logs llm-sandbox
```

### Connection refused
```bash
# Check service status
docker-compose ps

# Check health
curl http://localhost:8000/health
```

---

## 📝 License

MIT License - See [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Part of the **HENU OS** project. Contributions welcome!

---

**Built with ❤️ for HENU OS**
