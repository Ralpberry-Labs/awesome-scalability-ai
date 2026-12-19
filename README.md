# Awesome Scalability for AI: A Curated List of AI Infrastructure for LLM Inference, Training, Vector Search and LLMOps

A curated, opinionated list of AI infrastructure for building and scaling LLM systems: inference engines, distributed serving on Kubernetes, kernels and quantization, training and fine-tuning frameworks, GPU orchestration, vector databases and ANN libraries, data ingestion, gateways, caching, observability, evaluation, guardrails, GPU clouds, hardware, and engineering blog posts worth reading. It is for ML platform engineers, AI engineers and SREs choosing a stack, and for anyone learning how large-scale AI systems are built.

Every link was checked by hand or script when this list was last reviewed. Descriptions focus on what each project is for and when to pick it, not on marketing claims.

Last reviewed: December 2026

## Table of Contents

- [How to use this list](#how-to-use-this-list)
- [Best-of picks by scenario](#best-of-picks-by-scenario)
- [Inference engines and servers](#inference-engines-and-servers)
- [Local, edge and consumer-GPU inference](#local-edge-and-consumer-gpu-inference)
- [Distributed inference on Kubernetes](#distributed-inference-on-kubernetes)
- [Kernels, KV cache and performance libraries](#kernels-kv-cache-and-performance-libraries)
- [Quantization and model compression](#quantization-and-model-compression)
- [Training and fine-tuning frameworks](#training-and-fine-tuning-frameworks)
- [Reinforcement learning post-training](#reinforcement-learning-post-training)
- [Compute orchestration and scheduling](#compute-orchestration-and-scheduling)
- [GPU infrastructure on Kubernetes](#gpu-infrastructure-on-kubernetes)
- [Vector databases and search engines](#vector-databases-and-search-engines)
- [ANN and vector search libraries](#ann-and-vector-search-libraries)
- [Embeddings, retrieval and reranking](#embeddings-retrieval-and-reranking)
- [Data processing and document ingestion](#data-processing-and-document-ingestion)
- [Workflow orchestration and ML platforms](#workflow-orchestration-and-ml-platforms)
- [LLM gateways and routing](#llm-gateways-and-routing)
- [Caching](#caching)
- [Observability and tracing](#observability-and-tracing)
- [Evaluation and benchmarking](#evaluation-and-benchmarking)
- [Guardrails and security testing](#guardrails-and-security-testing)
- [Agent, RAG and application frameworks](#agent-rag-and-application-frameworks)
- [GPU clouds and inference platforms](#gpu-clouds-and-inference-platforms)
- [AI accelerators](#ai-accelerators)
- [Engineering blogs](#engineering-blogs)
- [Must-read articles and books](#must-read-articles-and-books)
- [Foundational papers](#foundational-papers)
- [Comparison: inference engines](#comparison-inference-engines)
- [Comparison: vector stores](#comparison-vector-stores)
- [FAQ](#faq)
- [Where to go next](#where-to-go-next)
- [Contributing](#contributing)
- [More free resources](#more-free-resources)

## How to use this list

- Start with [Best-of picks by scenario](#best-of-picks-by-scenario) if you need a default stack quickly.
- Each section is a table with **what it is** and **pick it when**, so you can shortlist without opening every link.
- Projects move fast. Before adopting one, check its licence, recent releases, and whether it supports your hardware and models.

## Best-of picks by scenario

| Scenario | Our pick | Why |
|----------|----------|-----|
| Serve an open model on NVIDIA GPUs with an OpenAI-compatible API | [vLLM](https://github.com/vllm-project/vllm) | Broad model and hardware support, continuous batching, PagedAttention, large community |
| Many requests sharing long prefixes, or heavy structured output | [SGLang](https://github.com/sgl-project/sglang) | Prefix caching (RadixAttention) and fast constrained decoding |
| Squeeze maximum performance from NVIDIA hardware | [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Vendor-optimised kernels and quantization paths |
| Run models on a laptop or Apple Silicon | [llama.cpp](https://github.com/ggml-org/llama.cpp) or [Ollama](https://github.com/ollama/ollama) | Quantized GGUF models on CPU, Metal and GPUs; Ollama adds easy model management |
| Kubernetes-native LLM serving at scale | [llm-d](https://github.com/llm-d/llm-d) or [vLLM production-stack](https://github.com/vllm-project/production-stack) | Cache-aware routing and disaggregation built around vLLM |
| Fine-tune a model on one GPU | [Unsloth](https://github.com/unslothai/unsloth) or [TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft) | Memory-efficient LoRA/QLoRA with simple APIs |
| Pre-train or fine-tune across many GPUs | [torchtitan](https://github.com/pytorch/torchtitan), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) or [DeepSpeed](https://github.com/microsoft/DeepSpeed) | Proven parallelism strategies at scale |
| RL post-training for reasoning | [verl](https://github.com/volcengine/verl) or [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Scalable RL pipelines integrated with fast rollout engines |
| Vectors next to your relational data | [pgvector](https://github.com/pgvector/pgvector) | One database, transactions, SQL filters |
| Dedicated vector search with filtering at scale | [Qdrant](https://github.com/qdrant/qdrant) or [Milvus](https://github.com/milvus-io/milvus) | Purpose-built indexes, quantization, distributed deployments |
| Hybrid keyword + vector search with ranking | [Vespa](https://github.com/vespa-engine/vespa) or [OpenSearch](https://github.com/opensearch-project/OpenSearch) | Mature full-text search with vector support |
| One API in front of many model providers | [LiteLLM](https://github.com/BerriAI/litellm) | Unified API, budgets, fallbacks, logging |
| LLM tracing and prompt management, self-hostable | [Langfuse](https://github.com/langfuse/langfuse) or [Arize Phoenix](https://github.com/Arize-ai/phoenix) | OpenTelemetry-friendly tracing plus evals |
| Prompt and RAG evaluation in CI | [promptfoo](https://github.com/promptfoo/promptfoo) or [Ragas](https://github.com/explodinggradients/ragas) | Declarative test cases, RAG-specific metrics |
| Red-teaming an LLM app | [garak](https://github.com/NVIDIA/garak) or [PyRIT](https://github.com/Azure/PyRIT) | Automated probes for jailbreaks, injection and leakage |
| Run batch GPU jobs across clouds cheaply | [SkyPilot](https://github.com/skypilot-org/skypilot) | Finds available GPUs across clouds and Kubernetes, handles spot instances |
| Parse PDFs and office files for RAG | [Docling](https://github.com/docling-project/docling) | Layout-aware parsing with tables, exports to Markdown and JSON |

## Inference engines and servers

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput LLM inference and serving engine with PagedAttention and continuous batching | You want a widely supported default for open-model serving |
| [SGLang](https://github.com/sgl-project/sglang) | Fast serving framework with RadixAttention prefix caching and structured generation | Workloads with shared prefixes, agents, or constrained outputs |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA library for optimised LLM inference on NVIDIA GPUs | You run NVIDIA hardware and want vendor-tuned performance |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | Distributed inference framework for disaggregated prefill/decode and KV-aware routing across engines | Multi-node serving of large or reasoning models |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | Hugging Face's LLM serving toolkit | You are invested in the Hugging Face ecosystem; check the project's current maintenance status |
| [Triton Inference Server](https://github.com/triton-inference-server/server) | NVIDIA multi-framework inference server (TensorRT, PyTorch, ONNX, Python backends) | Serving many model types, not only LLMs, behind one server |
| [KServe](https://github.com/kserve/kserve) | Kubernetes-native model serving platform with autoscaling and standard inference protocols | Standardising model serving on Kubernetes |
| [Ray](https://github.com/ray-project/ray) (Ray Serve) | Distributed Python framework with a serving library for composing models | Python-heavy pipelines that mix models and business logic |
| [BentoML](https://github.com/bentoml/BentoML) | Framework for packaging models and code into deployable inference services | Shipping custom inference APIs quickly |
| [MLServer](https://github.com/seldonio/mlserver) | Inference server implementing the V2 (Open Inference) protocol for Python ML models | Classic ML models alongside LLMs with a standard protocol |
| [LoRAX](https://github.com/predibase/lorax) | Multi-LoRA inference server that serves many fine-tuned adapters on one base model | Per-customer or per-task adapters at low cost |

## Local, edge and consumer-GPU inference

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | C/C++ inference for GGUF models on CPUs, Apple Silicon and GPUs, with a built-in server | Local, offline or CPU inference |
| [Ollama](https://github.com/ollama/ollama) | Tool to download, manage and run local models behind a simple API | Developers who want local models with minimal setup |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm) | Compiler-based deployment of LLMs to many backends, including phones and browsers | On-device and cross-platform deployment |
| [ExLlamaV2](https://github.com/turboderp-org/exllamav2) | Fast inference library for consumer NVIDIA GPUs with its own quantization format | Running large quantized models on gaming GPUs |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | Framework for hybrid CPU/GPU inference with kernel-level optimisations, aimed at large MoE models | Running very large models on limited GPU memory |
| [Open WebUI](https://github.com/open-webui/open-webui) | Self-hosted chat interface for local and remote models | A private ChatGPT-style UI on your own infrastructure |

## Distributed inference on Kubernetes

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [llm-d](https://github.com/llm-d/llm-d) | Kubernetes-native distributed inference stack built on vLLM, with cache-aware routing and disaggregated serving | Large-scale vLLM deployments on Kubernetes |
| [vLLM production-stack](https://github.com/vllm-project/production-stack) | Reference deployment of vLLM on Kubernetes with routing, observability and KV cache offloading | A supported starting point for vLLM clusters |
| [AIBrix](https://github.com/vllm-project/aibrix) | Cloud-native control-plane components for LLM inference (routing, autoscaling, LoRA management) | Building an internal inference platform |
| [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension) | Kubernetes project that adds model-aware load balancing to Gateway API implementations | Routing to model servers based on load, queues and LoRA adapters |
| [KubeRay](https://github.com/ray-project/kuberay) | Kubernetes operator for running Ray clusters | Ray Serve or Ray training jobs on Kubernetes |
| [Envoy AI Gateway](https://github.com/envoyproxy/ai-gateway) | Envoy-based gateway for routing and managing traffic to LLM providers and self-hosted models | You already run Envoy and want AI traffic policies |

## Kernels, KV cache and performance libraries

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Fast, memory-efficient exact attention kernels | Training or serving transformers on supported GPUs |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Kernel library for LLM serving (attention, sampling, KV cache operations) | Building or tuning an inference engine |
| [Triton](https://github.com/triton-lang/triton) | Language and compiler for writing custom GPU kernels in Python | Custom fused kernels without writing CUDA |
| [Liger Kernel](https://github.com/linkedin/Liger-Kernel) | Triton kernels for LLM training that reduce memory and increase throughput | Faster fine-tuning with drop-in kernel replacements |
| [LMCache](https://github.com/LMCache/LMCache) | KV cache layer that stores and reuses KV caches across requests and engines (GPU, CPU, disk) | Long shared contexts, multi-turn chat, RAG with repeated documents |
| [Punica](https://github.com/punica-ai/punica) | Research system and kernels for serving many LoRA adapters efficiently | Understanding multi-LoRA batching |
| [NCCL](https://github.com/NVIDIA/nccl) | NVIDIA collective communication library for multi-GPU and multi-node training and inference | Underlies most multi-GPU PyTorch workloads |

## Quantization and model compression

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [LLM Compressor](https://github.com/vllm-project/llm-compressor) | Library for applying quantization and sparsity to models for deployment with vLLM | Producing quantized checkpoints for vLLM |
| [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | NVIDIA library for quantization, pruning and distillation | Deploying with TensorRT-LLM or other NVIDIA stacks |
| [torchao](https://github.com/pytorch/ao) | PyTorch-native quantization and sparsity for training and inference | Staying inside PyTorch |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (GGUF tools) | Conversion and quantization tools for GGUF models | Local inference formats |

Background reading: [GPTQ](https://arxiv.org/abs/2210.17323) and [AWQ](https://arxiv.org/abs/2306.00978) introduced two widely used post-training weight quantization methods.

## Training and fine-tuning frameworks

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [PyTorch](https://github.com/pytorch/pytorch) ([FSDP docs](https://docs.pytorch.org/docs/stable/fsdp.html)) | The dominant deep learning framework; FSDP shards parameters, gradients and optimizer states | Most training work |
| [torchtitan](https://github.com/pytorch/torchtitan) | PyTorch-native platform for large-scale pre-training with composable parallelism | Learning or running modern parallelism in pure PyTorch |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | NVIDIA's library for training large transformers with tensor, pipeline and other parallelism | Very large models on NVIDIA clusters |
| [DeepSpeed](https://github.com/microsoft/DeepSpeed) | Microsoft library for distributed training (ZeRO optimizer sharding) and inference | Memory-efficient large-model training |
| [JAX](https://github.com/jax-ml/jax) | Composable transformations and XLA compilation for accelerators | TPU training or research codebases built on JAX |
| [Accelerate](https://github.com/huggingface/accelerate) | Hugging Face library that runs the same PyTorch code on one or many devices | Scaling an existing training script with little change |
| [Nanotron](https://github.com/huggingface/nanotron) | Minimal library for pre-training transformers with 3D parallelism | Readable large-scale training code |
| [LLM Foundry](https://github.com/mosaicml/llm-foundry) | Training and fine-tuning code for LLMs from the MosaicML team | End-to-end training recipes |
| [NeMo](https://github.com/NVIDIA/NeMo) | NVIDIA framework for building and training generative AI models | NVIDIA-centric training pipelines |
| [torchtune](https://github.com/meta-pytorch/torchtune) | PyTorch-native library of fine-tuning recipes | Hackable fine-tuning recipes in plain PyTorch; check current maintenance status |
| [Unsloth](https://github.com/unslothai/unsloth) | Memory-efficient fine-tuning with custom kernels | Fast LoRA/QLoRA on a single GPU |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Config-driven fine-tuning tool supporting many methods | Reproducible fine-tuning runs from YAML |
| [PEFT](https://github.com/huggingface/peft) | Parameter-efficient fine-tuning methods (LoRA and others) | Adapters on top of Transformers models |
| [TRL](https://github.com/huggingface/trl) | Library for SFT, preference optimisation (DPO) and RL training of language models | Post-training with Hugging Face tooling |

## Reinforcement learning post-training

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [verl](https://github.com/volcengine/verl) | Flexible RL training library for LLMs that integrates with vLLM and SGLang for rollouts | Large-scale RL with verifiable rewards |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Ray-based framework for RLHF and related algorithms at scale | Distributed PPO, GRPO and similar training |
| [TRL](https://github.com/huggingface/trl) | Trainers for GRPO, DPO, PPO and more | Smaller-scale experiments with simple APIs |

## Compute orchestration and scheduling

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [Ray](https://github.com/ray-project/ray) | Distributed compute framework for training, tuning, data processing and serving | Python workloads that need to scale beyond one machine |
| [SkyPilot](https://github.com/skypilot-org/skypilot) | Runs AI jobs on any cloud or Kubernetes cluster, finding available and cheaper GPUs | Multi-cloud GPU access and spot instances |
| [dstack](https://github.com/dstackai/dstack) | Open-source orchestration for AI workloads across clouds and on-prem | A simpler alternative to Kubernetes for AI teams |
| [Kueue](https://github.com/kubernetes-sigs/kueue) | Kubernetes-native job queueing and quota management | Sharing a GPU cluster fairly between teams |
| [Volcano](https://github.com/volcano-sh/volcano) | Batch scheduler for Kubernetes with gang scheduling | Distributed training jobs that need all pods scheduled together |
| [Kubeflow Trainer](https://github.com/kubeflow/trainer) | Kubernetes operator for distributed training and fine-tuning jobs | Running PyTorch and other training jobs on Kubernetes |

## GPU infrastructure on Kubernetes

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [NVIDIA GPU Operator](https://github.com/NVIDIA/gpu-operator) | Automates drivers, container toolkit, device plugin and monitoring on Kubernetes GPU nodes | Managing NVIDIA GPU nodes at scale |
| [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) | Exposes GPUs as schedulable Kubernetes resources | The minimum needed to schedule GPU pods |
| [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) | Lets containers access NVIDIA GPUs | Running GPU containers with Docker or containerd |
| [DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter) | Exports GPU metrics (utilisation, memory, power, errors) to Prometheus | GPU monitoring dashboards and alerts |
| [Prometheus](https://github.com/prometheus/prometheus) and [Grafana](https://github.com/grafana/grafana) | Metrics collection and dashboards | Standard monitoring for inference clusters |

## Vector databases and search engines

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [pgvector](https://github.com/pgvector/pgvector) | Vector similarity search extension for PostgreSQL (HNSW and IVFFlat indexes) | You already run PostgreSQL and have up to tens of millions of vectors |
| [pgvectorscale](https://github.com/timescale/pgvectorscale) | PostgreSQL extension that adds a disk-friendly ANN index on top of pgvector | Larger PostgreSQL vector workloads |
| [Qdrant](https://github.com/qdrant/qdrant) | Vector database in Rust with rich payload filtering and quantization | Filtered vector search as a dedicated service |
| [Milvus](https://github.com/milvus-io/milvus) | Distributed vector database designed for very large collections | Billion-scale vector search with many index types |
| [Weaviate](https://github.com/weaviate/weaviate) | Vector database with hybrid search and built-in vectorizer modules | Hybrid search with integrated embedding pipelines |
| [Chroma](https://github.com/chroma-core/chroma) | Developer-friendly embedding database | Prototypes and small to medium applications |
| [LanceDB](https://github.com/lancedb/lancedb) | Embedded and serverless vector database built on the Lance columnar format | Multimodal data and embedded or serverless deployments |
| [Vespa](https://github.com/vespa-engine/vespa) | Search and recommendation engine with vector search, ranking and real-time updates | Large-scale hybrid search with complex ranking |
| [Elasticsearch](https://github.com/elastic/elasticsearch) | Search engine with full-text and vector search | Existing Elasticsearch deployments adding semantic search |
| [OpenSearch](https://github.com/opensearch-project/OpenSearch) | Open-source search engine with k-NN and hybrid search | An open-source search stack with vector support |
| [Typesense](https://github.com/typesense/typesense) | Typo-tolerant search engine with vector search | Fast site and product search |
| [Meilisearch](https://github.com/meilisearch/meilisearch) | Search engine focused on developer experience, with hybrid search | Instant search for apps and websites |
| [sqlite-vec](https://github.com/asg017/sqlite-vec) | Vector search extension for SQLite | On-device and embedded applications |
| [Pinecone](https://www.pinecone.io/) | Managed vector database service | You want a fully managed service |
| [turbopuffer](https://turbopuffer.com/) | Managed vector and full-text search built on object storage | Large, cost-sensitive multi-tenant indexes |

## ANN and vector search libraries

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [FAISS](https://github.com/facebookresearch/faiss) | Library for efficient similarity search and clustering, CPU and GPU, many index types | Building custom vector search or benchmarking indexes |
| [hnswlib](https://github.com/nmslib/hnswlib) | Header-only C++ HNSW implementation with Python bindings | A fast, simple in-process HNSW index |
| [Annoy](https://github.com/spotify/annoy) | Approximate nearest neighbours with memory-mapped tree indexes | Read-only indexes shared across processes |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) | Vector similarity search library from Google Research | High-performance in-memory search |
| [USearch](https://github.com/unum-cloud/usearch) | Compact single-file vector search engine with many language bindings | Embedding search in many languages and platforms |
| [DiskANN](https://github.com/microsoft/DiskANN) | Graph-based ANN designed for indexes larger than RAM on SSDs | Billion-scale search on limited memory |

## Embeddings, retrieval and reranking

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) | High-performance server for embedding and reranking models | Self-hosting embeddings at volume |
| [Sentence Transformers](https://github.com/UKPLab/sentence-transformers) | Library for computing, training and fine-tuning embeddings and rerankers | Training or fine-tuning your own embedding models |
| [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) | Retrieval toolkit and models (the BGE family) for embeddings and reranking | Strong open embedding and reranker models |
| [ColBERT](https://github.com/stanford-futuredata/ColBERT) | Late-interaction retrieval model and library | Higher retrieval quality than single-vector embeddings |
| [RAGatouille](https://github.com/AnswerDotAI/RAGatouille) | Easy-to-use wrapper for ColBERT-style retrieval in RAG pipelines | Trying late interaction without deep integration work |
| [Pyserini](https://github.com/castorini/pyserini) | Toolkit for reproducible sparse (BM25) and dense retrieval research | Strong baselines and retrieval experiments |
| [MTEB](https://github.com/embeddings-benchmark/mteb) ([leaderboard](https://huggingface.co/spaces/mteb/leaderboard)) | Massive Text Embedding Benchmark | Comparing embedding models (then confirm on your own data) |

## Data processing and document ingestion

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [Docling](https://github.com/docling-project/docling) | Document conversion (PDF, DOCX, PPTX, HTML, images) with layout and table understanding | High-quality parsing for RAG |
| [Unstructured](https://github.com/Unstructured-IO/unstructured) | Library for partitioning and cleaning many document types | Broad file-type coverage in ingestion pipelines |
| [MarkItDown](https://github.com/microsoft/markitdown) | Converts office files, PDFs and more to Markdown | Quick, lightweight conversion to Markdown for LLMs |
| [Firecrawl](https://github.com/firecrawl/firecrawl) | Web crawling and scraping that outputs LLM-ready Markdown | Ingesting websites |
| [Crawl4AI](https://github.com/unclecode/crawl4ai) | Open-source crawler designed for LLM pipelines | Self-hosted web ingestion |
| [Datatrove](https://github.com/huggingface/datatrove) | Large-scale data processing for filtering and deduplicating training data | Building pre-training or fine-tuning datasets |
| [Daft](https://github.com/Eventual-Inc/Daft) | Distributed dataframe engine for multimodal data | Processing images, text and embeddings at scale in Python |
| [Apache Spark](https://github.com/apache/spark) | Distributed data processing engine | Existing big-data pipelines feeding AI systems |
| [DuckDB](https://github.com/duckdb/duckdb) | In-process analytical database | Fast local analytics on datasets and eval results |
| [Apache Arrow](https://github.com/apache/arrow) and [Lance](https://github.com/lancedb/lance) | Columnar in-memory format, and a columnar format optimised for ML and vector data | Efficient data interchange and ML datasets |

## Workflow orchestration and ML platforms

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [Temporal](https://github.com/temporalio/temporal) | Durable execution platform for long-running, reliable workflows | Agents and pipelines that must survive failures and resume |
| [Apache Airflow](https://github.com/apache/airflow) | Workflow scheduler for batch data pipelines | Scheduled ingestion and batch inference jobs |
| [Prefect](https://github.com/PrefectHQ/prefect) | Python-native workflow orchestration | Pythonic pipelines with less boilerplate |
| [Flyte](https://github.com/flyteorg/flyte) | Kubernetes-native workflow platform for data and ML | Reproducible ML pipelines on Kubernetes |
| [Metaflow](https://github.com/Netflix/metaflow) | Framework for building and managing ML projects from prototype to production | Data science teams that want simple, scalable workflows |
| [ZenML](https://github.com/zenml-io/zenml) | MLOps framework for portable ML and LLM pipelines | Standardising pipelines across infrastructure |
| [MLflow](https://github.com/mlflow/mlflow) | Experiment tracking, model registry and LLM evaluation and tracing | Tracking experiments and managing model versions |
| [Feast](https://github.com/feast-dev/feast) | Feature store for serving ML features consistently online and offline | Classic ML features feeding AI applications |

## LLM gateways and routing

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [LiteLLM](https://github.com/BerriAI/litellm) | SDK and proxy that call many LLM providers through one OpenAI-style API, with budgets and fallbacks | A self-hosted gateway for many providers |
| [Portkey Gateway](https://github.com/Portkey-AI/gateway) | Lightweight AI gateway with routing, retries, fallbacks and guardrail hooks | Fast routing layer in front of providers |
| [Envoy AI Gateway](https://github.com/envoyproxy/ai-gateway) | AI traffic management on Envoy | Platform teams standardised on Envoy |
| [Kong](https://github.com/Kong/kong) | API gateway with AI-specific plugins | Existing Kong deployments |
| [Helicone](https://github.com/helicone/helicone) | Open-source LLM observability platform with a proxy for logging, caching and rate limiting | Observability through a proxy with minimal code changes |
| [ai-panel](https://github.com/ai-dashboad/ai-panel) | MIT-licensed, self-hosted AI API gateway and token relay in Go (Kratos) with a React console, with OpenAI and Anthropic compatibility, upstream key-pool failover, rate limits and prepaid usage billing | Teams that want to self-host a gateway and issue metered API keys |

## Caching

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [LMCache](https://github.com/LMCache/LMCache) | KV cache reuse and offloading for inference engines | Repeated long contexts in self-hosted serving |
| [GPTCache](https://github.com/zilliztech/GPTCache) | Semantic cache library for LLM responses | Experimenting with semantic response caching |
| [Redis](https://github.com/redis/redis) | In-memory data store with vector search capabilities | Exact and semantic caching, rate limiting and session state |

## Observability and tracing

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [Langfuse](https://github.com/langfuse/langfuse) | LLM engineering platform: tracing, prompt management, evals, datasets | A self-hostable all-in-one LLM observability stack |
| [Arize Phoenix](https://github.com/Arize-ai/phoenix) | Open-source tracing and evaluation for LLM apps, built on OpenTelemetry | Debugging and evaluating RAG and agents |
| [OpenInference](https://github.com/arize-ai/openinference) | OpenTelemetry instrumentation conventions and libraries for AI applications | Vendor-neutral AI tracing |
| [OpenLLMetry](https://github.com/traceloop/openllmetry) | OpenTelemetry-based instrumentation for LLM frameworks and providers | Sending LLM traces to any OpenTelemetry backend |
| [Opik](https://github.com/comet-ml/opik) | Open-source platform for tracing, evaluating and monitoring LLM apps | Tracing plus evaluation in one tool |
| [OpenLIT](https://github.com/openlit/openlit) | OpenTelemetry-native observability for LLMs, vector DBs and GPUs | Unified AI and GPU monitoring |
| [Weave](https://github.com/wandb/weave) | Toolkit for tracking and evaluating LLM applications | Teams already using Weights & Biases |
| [Evidently](https://github.com/evidentlyai/evidently) | Evaluation and monitoring for ML and LLM systems, including data drift | Monitoring data and output quality over time |
| [OpenTelemetry Python](https://github.com/open-telemetry/opentelemetry-python) | Standard SDK for traces, metrics and logs | The foundation for vendor-neutral instrumentation |

## Evaluation and benchmarking

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [promptfoo](https://github.com/promptfoo/promptfoo) | CLI and library for testing prompts, models and RAG, plus red-teaming | Evals in CI with declarative test files |
| [Ragas](https://github.com/explodinggradients/ragas) | Evaluation metrics for RAG and LLM applications | RAG-specific metrics such as faithfulness and context recall |
| [DeepEval](https://github.com/confident-ai/deepeval) | Pytest-style evaluation framework for LLM apps | Unit-test style evals in Python |
| [Inspect](https://github.com/UKGovernmentBEIS/inspect_ai) | Framework for large language model evaluations from the UK AI Security Institute | Rigorous capability and safety evaluations, including agents |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Framework for evaluating models on many academic benchmarks | Benchmarking base and fine-tuned models |
| [TruLens](https://github.com/truera/trulens) | Evaluation and tracking for LLM experiments | Feedback functions for RAG quality |
| [LLMPerf](https://github.com/ray-project/llmperf) | Tool for load-testing and benchmarking LLM APIs | Comparing latency and throughput of endpoints |
| [GuideLLM](https://github.com/vllm-project/guidellm) | Tool for evaluating and optimising LLM deployments under realistic load | Capacity planning for vLLM and other servers |
| [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) | Industry benchmark suite for inference performance across hardware | Comparing hardware vendors on standard workloads |
| [Artificial Analysis](https://artificialanalysis.ai/) | Independent comparisons of model quality, speed and price across providers | Shortlisting hosted models and providers |
| [LMArena](https://lmarena.ai/) | Crowdsourced pairwise model comparisons with public leaderboards | A signal of general user preference (not task-specific quality) |

## Guardrails and security testing

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) | Toolkit for programmable guardrails (topical, safety, retrieval rails) in conversational systems | Policy-driven dialogue control |
| [Guardrails AI](https://github.com/guardrails-ai/guardrails) | Framework of validators for LLM inputs and outputs | Validating structure and content of outputs |
| [LLM Guard](https://github.com/protectai/llm-guard) | Security scanners for prompts and responses (injection, PII, toxicity) | Drop-in input and output scanning |
| [Presidio](https://github.com/microsoft/presidio) | PII detection and anonymisation | Redacting personal data before it reaches a model or logs |
| [PurpleLlama](https://github.com/meta-llama/PurpleLlama) | Meta's tools for LLM safety, including Llama Guard classifiers and security benchmarks | Open safety classifiers and cyber-security evals |
| [garak](https://github.com/NVIDIA/garak) | LLM vulnerability scanner with many probes | Automated red-teaming |
| [PyRIT](https://github.com/Azure/PyRIT) | Python Risk Identification Tool for generative AI red-teaming | Orchestrated multi-turn attack campaigns |

## Agent, RAG and application frameworks

Infrastructure-relevant frameworks; choose based on how much control you need.

| Project | What it is | Pick it when |
|---------|-----------|--------------|
| [Model Context Protocol](https://modelcontextprotocol.io/) | Open protocol for connecting AI apps to tools and data | Reusable tool integrations across AI clients |
| [LangGraph](https://github.com/langchain-ai/langgraph) | Library for stateful, graph-based agent workflows with persistence | Controllable, long-running agents |
| [LlamaIndex](https://github.com/run-llama/llama_index) | Framework for data-connected LLM apps, especially RAG | Many data connectors and retrieval strategies |
| [DSPy](https://github.com/stanfordnlp/dspy) | Framework for programming (not prompting) LM pipelines with optimisers | Optimising prompts and pipelines against a metric |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) | Type-safe Python agent framework | Python teams that value typing and validation |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | Lightweight multi-agent framework with handoffs, guardrails and tracing | Simple agent orchestration in Python |
| [CrewAI](https://github.com/crewAIInc/crewAI) | Framework for role-based multi-agent systems | Multi-agent prototypes with defined roles |
| [AutoGen](https://github.com/microsoft/autogen) | Framework for multi-agent conversations and event-driven agents | Research and experimentation with agent teams |
| [Llama Stack](https://github.com/meta-llama/llama-stack) | Standardised APIs and server for building generative AI applications | A portable app stack across providers |
| [Mem0](https://github.com/mem0ai/mem0) | Memory layer for AI agents | Persistent user and agent memory |
| [Letta](https://github.com/letta-ai/letta) | Platform for stateful agents with long-term memory | Agents that manage their own memory |
| [GraphRAG](https://github.com/microsoft/graphrag) | Graph-based RAG pipeline that builds a knowledge graph from documents | Global, multi-hop questions over a corpus |
| [RAGFlow](https://github.com/infiniflow/ragflow) | RAG engine with deep document understanding and a UI | A self-hosted RAG application with document parsing |
| [Dify](https://github.com/langgenius/dify) | Platform for building LLM apps and workflows with a visual editor | Low-code LLM apps and internal tools |
| [n8n](https://github.com/n8n-io/n8n) | Workflow automation platform with AI nodes | Automations that mix AI with business tools |

## GPU clouds and inference platforms

Managed options, listed alphabetically within each group. Pricing, regions and GPU availability change often; compare current offers directly.

| Type | Providers |
|------|-----------|
| GPU clouds | [CoreWeave](https://www.coreweave.com/), [Lambda](https://lambda.ai/), [RunPod](https://www.runpod.io/), [Vast.ai](https://vast.ai/) (marketplace) |
| Serverless GPU and model deployment | [Baseten](https://www.baseten.co/), [Modal](https://modal.com/), [Replicate](https://replicate.com/) |
| Hosted open-model inference APIs | [Fireworks AI](https://fireworks.ai/), [Together AI](https://www.together.ai/) |
| Specialised inference hardware as a service | [Cerebras](https://www.cerebras.ai/), [Groq](https://groq.com/) |

## AI accelerators

| Accelerator | Vendor page |
|-------------|-------------|
| NVIDIA data-center GPUs (for example H100) | [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) |
| AMD Instinct accelerators | [AMD Instinct](https://www.amd.com/en/products/accelerators/instinct.html) |
| Google Cloud TPU | [Cloud TPU](https://cloud.google.com/tpu) |
| AWS Trainium (training) | [AWS Trainium](https://aws.amazon.com/ai/machine-learning/trainium/) |
| AWS Inferentia (inference) | [AWS Inferentia](https://aws.amazon.com/ai/machine-learning/inferentia/) |

What to compare: memory capacity and bandwidth (they bound model size and decode speed), interconnect bandwidth between chips (bounds multi-chip scaling), supported numeric formats (BF16, FP8, lower), software ecosystem maturity, and real availability and price in your regions.

## Engineering blogs

| Blog | Why read it |
|------|-------------|
| [vLLM blog](https://blog.vllm.ai/) | Release deep dives on serving internals |
| [LMSYS blog](https://lmsys.org/blog/) | SGLang, serving research and model evaluation |
| [PyTorch blog](https://pytorch.org/blog/) | Training and inference performance work in PyTorch |
| [Hugging Face blog](https://huggingface.co/blog) | Practical guides on models, fine-tuning and serving |
| [NVIDIA Technical Blog](https://developer.nvidia.com/blog/) | GPU performance, inference optimisation and libraries |
| [Engineering at Meta](https://engineering.fb.com/) | Large-scale AI infrastructure, networking and data centers |
| [Anthropic Engineering](https://www.anthropic.com/engineering) | Agents, evaluations and tooling in practice |
| [Netflix Technology Blog](https://netflixtechblog.com/) | ML platforms and recommendation systems at scale |
| [Databricks blog](https://www.databricks.com/blog) | Data and AI platform engineering, LLM training and inference |
| [Anyscale blog](https://www.anyscale.com/blog) | Ray, distributed training and serving |
| [Cloudflare blog](https://blog.cloudflare.com/) | Edge inference and network engineering |
| [GitHub blog: AI and ML](https://github.blog/ai-and-ml/) | Building AI developer tools at scale |
| [Google Research blog](https://research.google/blog/) | Research behind efficient models and systems |
| [AI at Meta blog](https://ai.meta.com/blog/) | Model releases and infrastructure |
| [AWS Machine Learning blog](https://aws.amazon.com/blogs/machine-learning/) | Deploying and scaling ML on AWS |
| [Google Cloud AI and ML blog](https://cloud.google.com/blog/products/ai-machine-learning) | Serving and training on Google Cloud |
| [Shopify Engineering](https://shopify.engineering/) | Applied ML and platform engineering in commerce |
| [Stripe engineering blog](https://stripe.com/blog/engineering) | Reliable infrastructure and ML in payments |

## Must-read articles and books

| Title | What you will learn |
|-------|---------------------|
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | A free book on the arithmetic of training and serving LLMs on accelerators: rooflines, sharding, parallelism |
| [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Training LLMs on GPU clusters: data, tensor, pipeline and context parallelism explained with experiments |
| [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) | Back-of-the-envelope math for inference latency, memory and batching |
| [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) | Why KV cache memory management unlocks throughput |
| [vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) | How a major serving engine re-architected its core |
| [Fast and Expressive LLM Inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/) | Prefix caching and structured generation |
| [Achieve 23x LLM inference throughput and reduce p50 latency (continuous batching)](https://www.anyscale.com/blog/continuous-batching-llm-inference) | Why iteration-level batching matters |
| [LLM Inference Performance Engineering Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | Metrics, batching, parallelism and hardware choices |
| [Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) | Overview of KV cache, batching, parallelism and quantization |
| [Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) | Fast inference in plain PyTorch with compilation, quantization and speculative decoding |
| [Introducing NVIDIA Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) | Disaggregated serving and KV-aware routing |
| [Building Meta's GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/) | Cluster design for large-scale training |
| [RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/) | Networking for GPU clusters |
| [Scaling Kubernetes to 7,500 nodes](https://openai.com/index/scaling-kubernetes-to-7500-nodes/) | Running very large Kubernetes clusters for ML workloads |
| [Building effective AI agents](https://www.anthropic.com/engineering/building-effective-agents) | When to use workflows versus agents, and common patterns |
| [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) | Engineering lessons from a production multi-agent system |
| [Introducing multi-backends (TRT-LLM, vLLM) support for Text Generation Inference](https://huggingface.co/blog/tgi-multi-backend) | How a serving front end can sit on top of several inference engines |

## Foundational papers

| Topic | Paper |
|-------|-------|
| Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Scaling laws | [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) |
| Attention kernels | [FlashAttention](https://arxiv.org/abs/2205.14135) |
| Serving | [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) |
| Speculative decoding | [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) |
| KV-efficient attention | [Multi-query attention](https://arxiv.org/abs/1911.02150), [GQA](https://arxiv.org/abs/2305.13245) |
| Fine-tuning | [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314) |
| Quantization | [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978) |
| Vector search | [HNSW](https://arxiv.org/abs/1603.09320) |
| Retrieval | [RAG](https://arxiv.org/abs/2005.11401), [ColBERT](https://arxiv.org/abs/2004.12832) |

## Comparison: inference engines

| | vLLM | SGLang | TensorRT-LLM | llama.cpp | Ollama |
|---|------|--------|--------------|-----------|--------|
| Primary target | Data-center GPUs | Data-center GPUs | NVIDIA GPUs | CPUs, Apple Silicon, consumer GPUs | Desktops and laptops |
| Continuous batching | Yes | Yes | Yes | Basic server batching | Limited, focused on single users |
| Prefix caching | Yes | Yes (RadixAttention) | Yes | Prompt cache | Via backend |
| Structured output | Yes | Yes, a strength | Yes | Grammars (GBNF) | JSON mode and schemas |
| Typical model format | Hugging Face checkpoints, quantized variants | Hugging Face checkpoints, quantized variants | Built engines from checkpoints | GGUF | GGUF-based model library |
| Best for | General production serving | Prefix-heavy and structured workloads | Peak NVIDIA performance | Local and edge | Developer laptops |

## Comparison: vector stores

| | pgvector | Qdrant | Milvus | Weaviate | OpenSearch / Elasticsearch | Chroma |
|---|----------|--------|--------|----------|----------------------------|--------|
| Deployment | PostgreSQL extension | Standalone or cluster | Standalone or distributed | Standalone or cluster | Search cluster | Embedded or server |
| Strength | SQL, transactions, joins | Filtering, quantization | Very large scale | Hybrid search, modules | Full-text plus vectors | Simplicity |
| Hybrid keyword search | Via PostgreSQL full-text | Supported (sparse vectors) | Supported | Built in | Built in, strongest | Basic |
| Good up to | Tens of millions of vectors per node, more with tuning | Hundreds of millions+ | Billions | Hundreds of millions+ | Hundreds of millions+ | Millions |
| Choose when | You already use PostgreSQL | You need a fast dedicated vector service | Scale is the main concern | You want integrated vectorization | Search is the core product | Prototyping |

Scale figures are rough guidance; real limits depend on dimensions, quantization, hardware and filters. Benchmark with your own data.

## FAQ

**What is AI infrastructure?**
The systems that make AI models usable in production: compute (GPUs and accelerators), training and inference software, data pipelines, retrieval and vector search, gateways, observability, evaluation and security. It is the AI-specific layer on top of classic cloud infrastructure.

**What is the best LLM inference engine?**
There is no single best engine. vLLM is the most common default for open models on GPUs, SGLang excels at prefix-heavy and structured workloads, TensorRT-LLM gives the highest performance on NVIDIA hardware with more setup, and llama.cpp or Ollama are best for local use. Benchmark on your model, hardware and traffic pattern.

**Do I need a vector database for RAG?**
Not always. For small corpora, an in-process library or PostgreSQL with pgvector is enough. Move to a dedicated vector database when scale, filtering, hybrid search or operational features require it.

**Should I self-host models or use APIs?**
Use APIs to start and for the hardest tasks. Self-host when volume is high and steady, data must stay in your environment, or you need customisation such as fine-tuned adapters. Many teams run both behind a gateway.

**How do I choose GPUs for inference?**
Start from memory: model weights at your chosen precision plus KV cache for your target concurrency and context length. Then compare memory bandwidth (decode speed), interconnect (multi-GPU models), software support and real availability and price.

**How often is this list updated?**
Entries are reviewed periodically; the review date is at the top. Open an issue or PR if a project is archived, renamed or missing.

## Where to go next

- Learn the arithmetic: [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) and [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/).
- Learn distributed training: [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook).
- Read the docs of your chosen engine, starting with [vLLM documentation](https://docs.vllm.ai/).
- Secure what you build: [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/).

## Contributing

PRs are welcome. Keep entries accurate:

- Add projects that are actively maintained, open source or widely used, and relevant to building or scaling AI systems.
- Use the table format: name with link, a neutral one-line description, and "pick it when".
- Check that every link works and that descriptions match the project's own documentation. No affiliate links or marketing claims.
- Remove or mark entries that are archived or unmaintained.

If this helped you, a star helps others find it.

## More free resources
Part of the [Ralpberry Labs](https://github.com/Ralpberry-Labs) open-source collection. See also [Top 100 Open Source](https://github.com/Ralpberry-Labs/top-100-oss).
