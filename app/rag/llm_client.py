import os
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


MODEL_CONFIGS = {
    "0.8b": {
        "base_url": os.getenv("VLLM_08B_BASE_URL"),
        "api_key": os.getenv("VLLM_08B_API_KEY", "EMPTY"),
        "model": os.getenv("VLLM_08B_MODEL"),
    },
    "2b": {
        "base_url": os.getenv("VLLM_2B_BASE_URL"),
        "api_key": os.getenv("VLLM_2B_API_KEY", "EMPTY"),
        "model": os.getenv("VLLM_2B_MODEL"),
    },
    "4b": {
        "base_url": os.getenv("VLLM_4B_BASE_URL"),
        "api_key": os.getenv("VLLM_4B_API_KEY", "EMPTY"),
        "model": os.getenv("VLLM_4B_MODEL"),
    },
}


def get_client(model_size: str):
    config = MODEL_CONFIGS[model_size]

    return OpenAI(
        base_url=config["base_url"],
        api_key=config["api_key"],
        default_headers={
            "ngrok-skip-browser-warning": "true"
        }
    )


def _thinking_close_tag() -> str:
    return "</" + "redacted_thinking>"


THINKING_LEAK_MARKERS = [
    "thinking process",
    "analyze the request",
    "drafting the response",
    "internal monologue",
    "refining constraints",
    "review document content",
    "**constraint",
    "*   role:",
    "*   constraint",
]


def contains_thinking_leak(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in THINKING_LEAK_MARKERS)


def strip_thinking_output(text: str) -> str:
    """
    Removes Qwen thinking/reasoning text and keeps the user-facing answer.
    """

    if not text:
        return ""

    cleaned = text.strip()
    thinking_close = _thinking_close_tag()

    if thinking_close in cleaned:
        cleaned = cleaned.split(thinking_close)[-1].strip()

    if contains_thinking_leak(cleaned):
        answer_match = re.search(
            r"(?is)((?:Managing stress|Here (?:is|are)|To manage stress).+?(?:\nSources:\s*.+)?)\s*$",
            cleaned,
        )
        if answer_match:
            return answer_match.group(1).strip()

        bullet_block = re.search(
            r"(?is)((?:.+\n)?(?:[ \t]*[-•]\s+.+\n?){2,}(?:\nSources:\s*.+)?)",
            cleaned,
        )
        if bullet_block:
            block = bullet_block.group(1).strip()
            lines = [line for line in block.splitlines() if not contains_thinking_leak(line)]
            if lines:
                return "\n".join(lines).strip()

        return ""

    if "FINAL_ANSWER:" in cleaned.upper():
        cleaned = cleaned.split("FINAL_ANSWER:")[-1].strip()
        if cleaned.startswith(":"):
            cleaned = cleaned[1:].strip()

    return cleaned.strip()


def create_chat_completion(
    client: OpenAI,
    model: str,
    messages: list,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool = False,
):
    request_kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if not enable_thinking:
        request_kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": False}
        }

    return client.chat.completions.create(**request_kwargs)


META_SIGNALS = [
    "goal:",
    "task:",
    "synthesize",
    "thinking process",
    "step 1",
    "step 2",
    "constraint",
    "draft",
    "final check",
    "output generation",
    "analyze",
    "review against",
]


def _looks_like_meta_instruction(text: str) -> bool:
    if not text:
        return True

    lower = text.lower().strip()

    if len(lower) < 40:
        return True

    return any(signal in lower for signal in META_SIGNALS)


def _extract_after_markers(text: str) -> str:
    marker_patterns = [
        r"FINAL_ANSWER\s*:\s*",
        r"Final Answer\s*:\s*",
        r"Final Output Generation\s*:\s*",
        r"Final Output\s*:\s*",
    ]

    for pattern in marker_patterns:
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        if matches:
            return text[matches[-1].end():].strip()

    return text


def _line_is_meta(line: str) -> bool:
    if not line.strip():
        return False

    lower = line.lower().strip()
    return any(signal in lower for signal in META_SIGNALS) or lower.startswith(
        ("goal:", "task:", "wait,", "review against", "final check")
    )


def clean_grounded_response(answer: str) -> str:
    """
    Cleans 4B grounded answers while keeping bullet points and numbered tips.
    """

    if not answer:
        return ""

    text = answer.strip()

    thinking_tag = "</" + "redacted_thinking>"
    if thinking_tag in text:
        text = text.split(thinking_tag)[-1].strip()

    text = _extract_after_markers(text)
    text = re.split(
        r"\n\s*(Wait,|Wait\.|Review against constraints|Final Check|I need to|Let's make sure|Ensure it meets)",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    output_lines = []
    started = False

    for line in text.splitlines():
        stripped = line.strip()

        if not started:
            if not stripped:
                continue
            if stripped.upper().startswith("FINAL_ANSWER"):
                after_marker = re.sub(r"^FINAL_ANSWER\s*:\s*", "", stripped, flags=re.IGNORECASE)
                if after_marker:
                    output_lines.append(after_marker)
                    started = True
                continue
            if _line_is_meta(stripped):
                continue
            started = True

        if _line_is_meta(stripped) and output_lines:
            break

        output_lines.append(line)

    result = "\n".join(output_lines).strip()
    return result if result else text.strip()


def _pick_best_paragraph(text: str) -> str:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]

    good_paragraphs = []
    for paragraph in paragraphs:
        if _line_is_meta(paragraph.splitlines()[0]):
            continue
        if paragraph.startswith("#"):
            continue
        good_paragraphs.append(paragraph)

    if good_paragraphs:
        return max(good_paragraphs, key=len)

    sentences = re.findall(r"([A-Z][^.\n!?]{20,400}[.!?])", text)
    for sentence in reversed(sentences):
        if not _looks_like_meta_instruction(sentence):
            return sentence.strip()

    return text.strip()


def clean_llm_response(answer: str) -> str:
    """
    Removes visible thinking/reasoning text from model output.
    Keeps only the final usable answer.
    """

    if not answer:
        return ""

    text = answer.strip()

    thinking_tag = "</" + "redacted_thinking>"
    if thinking_tag in text:
        text = text.split(thinking_tag)[-1].strip()

    text = _extract_after_markers(text)

    text = re.split(
        r"\n\s*(Wait,|Wait\.|Review against constraints|Final Check|I need to|Let's make sure|Ensure it meets)",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    if (
        "Thinking Process" in text
        or "*   Task:" in text
        or "Goal:" in text
    ):
        text = _pick_best_paragraph(text)

    return text.strip()


def _is_teaser_answer(text: str) -> bool:
    lower = text.lower().strip()
    teaser_phrases = [
        "these tips can help",
        "here are some tips",
        "the following tips",
        "manage stressful situations",
    ]
    has_list = "\n-" in text or "\n•" in text or re.search(r"\n\s*\d+[\).\s]", text)
    return any(phrase in lower for phrase in teaser_phrases) and not has_list and len(text) < 220


def call_llm(
    prompt: str,
    model_size: str = "0.8b",
    system_prompt: str = "You are a helpful assistant.",
    temperature: float = 0.2,
    max_tokens: int = 500,
    response_style: str = "default",
) -> str:
    config = MODEL_CONFIGS[model_size]

    if not config["base_url"]:
        raise ValueError(f"Base URL not found for model size {model_size}. Check .env.")

    if not config["model"]:
        raise ValueError(f"Model name not found for model size {model_size}. Check .env.")

    client = get_client(model_size)

    response = create_chat_completion(
        client=client,
        model=config["model"],
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        enable_thinking=False,
    )

    raw_answer = response.choices[0].message.content or ""

    if response_style == "grounded":
        cleaned = strip_thinking_output(clean_grounded_response(raw_answer))
        if len(cleaned.strip()) < 80:
            thinking_tag = "</" + "redacted_thinking>"
            minimal = raw_answer.strip()
            if thinking_tag in minimal:
                minimal = minimal.split(thinking_tag)[-1].strip()
            if len(minimal) > len(cleaned):
                cleaned = minimal
        if _is_teaser_answer(cleaned):
            fallback = clean_grounded_response(_extract_after_markers(raw_answer))
            if fallback and len(fallback) > len(cleaned):
                cleaned = fallback
        return cleaned.strip()

    cleaned = strip_thinking_output(clean_llm_response(raw_answer))

    if _looks_like_meta_instruction(cleaned):
        fallback = _pick_best_paragraph(raw_answer)
        if not _looks_like_meta_instruction(fallback):
            return fallback

    return cleaned