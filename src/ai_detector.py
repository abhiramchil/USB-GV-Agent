"""Rule-based detection of AI and ML usage in repository text files."""

from dataclasses import dataclass
import re
from typing import Pattern

from ai_classifier import AIUsageClassifier, DEFAULT_MODEL_PATH, get_classifier
from models import AIFinding, RepositoryAIProfile
from scanner import RepositoryFile


@dataclass(frozen=True)
class DetectionRule:
    category: str
    technology: str
    patterns: tuple[Pattern[str], ...]
    explanation: str


def rule(category: str, technology: str, patterns: tuple[str, ...], explanation: str) -> DetectionRule:
    return DetectionRule(
        category=category,
        technology=technology,
        patterns=tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns),
        explanation=explanation,
    )


AI_RULES = [
    rule("MODEL_PROVIDER", "OpenAI", (r"\bopenai\b", r"api\.openai\.com"), "Repository imports or configures the OpenAI platform."),
    rule("MODEL_PROVIDER", "Azure OpenAI", (r"azure\s*openai", r"azure\.com/openai", r"azure_openai"), "Repository references Azure OpenAI services."),
    rule("MODEL_PROVIDER", "Anthropic", (r"\banthropic\b", r"\bclaude\b"), "Repository references Anthropic or Claude services."),
    rule("MODEL_PROVIDER", "Google Generative AI", (r"google\.generativeai", r"google\s+gen(?:erative)?\s*ai", r"\bgemini\b"), "Repository references Google Generative AI or Gemini."),
    rule("MODEL_PROVIDER", "Hugging Face", (r"huggingface", r"from\s+transformers\s+import", r"transformers\."), "Repository uses Hugging Face or its Transformers ecosystem."),
    rule("MODEL_PROVIDER", "LangChain", (r"\blangchain\b",), "Repository imports or configures LangChain."),
    rule("MODEL_PROVIDER", "LlamaIndex", (r"llama[_-]?index",), "Repository imports or configures LlamaIndex."),
    rule("MODEL_PROVIDER", "Amazon Bedrock", (r"\bbedrock\b", r"boto3.*bedrock"), "Repository references Amazon Bedrock."),
    rule("MODEL_PROVIDER", "Ollama", (r"\bollama\b", r"localhost:\s*11434"), "Repository references a local Ollama model service."),
    rule("MODEL_PROVIDER", "PyTorch/TensorFlow", (r"\btorch\b", r"\btensorflow\b", r"\bkeras\b"), "Repository references a machine-learning framework."),
    rule("MODEL_USAGE", "Model inference", (r"\b(?:chat\.)?completions?\b", r"\b(?:generate|invoke|predict|infer|pipeline)\s*\(", r"model\s*=\s*[\"'](?:gpt|claude|gemini|llama|mistral)"), "Repository contains a model invocation or inference call."),
    rule("MODEL_USAGE", "Named model", (r"\b(?:gpt-[\w.-]+|claude-[\w.-]+|gemini-[\w.-]+|llama[\w.-]*|mistral[\w.-]*)\b",), "Repository names a foundation model."),
    rule("PROMPT_USAGE", "Prompt", (r"\b(?:system\s+prompt|user\s+prompt|prompt_template|prompts?)\b",), "Repository constructs or stores prompts sent to an AI model."),
    rule("EMBEDDINGS", "Embeddings", (r"\bembeddings?\b", r"embed_documents?\s*\(", r"text-embedding-[\w.-]+"), "Repository creates or consumes vector embeddings."),
    rule("VECTOR_DATABASE", "Vector database", (r"\b(?:pinecone|chroma(?:db)?|weaviate|qdrant|milvus|pgvector)\b", r"vector\s*(?:database|store|db)"), "Repository references vector storage or retrieval infrastructure."),
    rule("RAG", "RAG", (r"\bRAG\b", r"retrieval[-_ ]augmented", r"\bretriever\b", r"similarity_search"), "Repository implements retrieval-augmented generation patterns."),
    rule("AI_AGENT", "AI agent framework", (r"\b(?:autogen|crewai|langgraph|semantic_kernel|smolagents)\b", r"\b(?:ai|llm)[-_ ]agent\b", r"agent_executor"), "Repository references an AI agent or agent framework."),
    rule("MCP", "Model Context Protocol", (r"\bmcp\b", r"model\s+context\s+protocol", r"mcp[_-](?:server|client)"), "Repository references Model Context Protocol components."),
    rule("AI_DATA_FLOW", "AI document data flow", (r"\b(?:chunk(?:ing|er)?|document\s+loader|unstructured|ingest(?:ion)?)\b", r"\b(?:retrieval|context)\s*(?:pipeline|window)\b"), "Repository appears to prepare or route data through an AI context pipeline."),
    rule("AI_CONFIGURATION", "AI configuration", (r"\b(?:OPENAI|ANTHROPIC|GEMINI|AZURE_OPENAI|MODEL_NAME|EMBEDDING_MODEL)_[A-Z_]*\b", r"\b(?:temperature|max_tokens|top_p)\b"), "Repository contains configuration commonly used to control AI model behavior."),
]


def detect_ai_usage(
    files: list[RepositoryFile],
    repository: str,
    classifier: AIUsageClassifier | None = None,
) -> RepositoryAIProfile:
    """Find rule candidates and validate only those candidates with the classifier.

    Candidates scoring below 0.50 are rejected; 0.50 to below 0.75 are kept as
    low-confidence findings needing manual verification; 0.75+ are high confidence.

    The classifier is intentionally not run on every repository line. Before a
    model is trained, the rule-only behavior remains available so the scanner
    can still produce candidate evidence and guide the training workflow.
    """
    if classifier is None and DEFAULT_MODEL_PATH.exists():
        classifier = get_classifier(DEFAULT_MODEL_PATH)  # cached: model is loaded once per process

    findings: list[AIFinding] = []
    providers: set[str] = set()
    models: set[str] = set()
    features: set[str] = set()

    for repository_file in files:
        lines = repository_file.content.splitlines()
        for line_number, line in enumerate(lines, start=1):
            for detection_rule in AI_RULES:
                if not any(pattern.search(line) for pattern in detection_rule.patterns):
                    continue
                evidence = line.strip()[:500]
                classifier_result = classifier.predict(evidence) if classifier else None
                if classifier_result and not classifier_result["is_ai_usage"]:
                    continue
                findings.append(
                    AIFinding(
                        file_path=repository_file.path,
                        line_number=line_number,
                        category=detection_rule.category,
                        detected_technology=detection_rule.technology,
                        evidence=evidence,
                        explanation=detection_rule.explanation,
                        trigger_rule=detection_rule.explanation,
                        classifier_confidence=(classifier_result["confidence"] if classifier_result else None),
                        classifier_status=(classifier_result["status"] if classifier_result else "UNVALIDATED"),
                        confidence_tier=(classifier_result["confidence_tier"] if classifier_result else "UNVALIDATED"),
                        requires_manual_verification=(
                            classifier_result["requires_manual_verification"] if classifier_result else False
                        ),
                    )
                )
                if detection_rule.category == "MODEL_PROVIDER":
                    providers.add(detection_rule.technology)
                if detection_rule.category == "MODEL_USAGE" and detection_rule.technology == "Named model":
                    models.update(match.group(0) for pattern in detection_rule.patterns for match in pattern.finditer(line))
                if detection_rule.category not in {"MODEL_PROVIDER", "MODEL_USAGE", "AI_CONFIGURATION"}:
                    features.add(detection_rule.technology)

    return RepositoryAIProfile(
        repository=repository,
        uses_ai=bool(findings),
        providers=sorted(providers),
        models=sorted(models),
        ai_features=sorted(features),
        findings=findings,
    )