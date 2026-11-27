import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from adopt_generation import adopt_generation
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import log_consent
from loguru import logger
from pydantic import ValidationError
from yaml_parser import validate_and_fix_yaml

# The debug log holds every model answer. It is cut every day and kept for LOG_RETENTION
# (default 14 days); it was kept without a limit in files of 500 MB (NLP24). LOG_FILE empty
# switches the file off; LOG_ROTATION or LOG_RETENTION empty keeps the default (loguru cannot
# read an empty value, and the service would not start).
LOG_FILE = os.getenv("LOG_FILE", f"{__name__}.log")
LOG_ROTATION = os.getenv("LOG_ROTATION", "").strip() or "1 day"
LOG_RETENTION = os.getenv("LOG_RETENTION", "").strip() or "14 days"
if LOG_FILE:
    logger.add(LOG_FILE, rotation=LOG_ROTATION, retention=LOG_RETENTION)

load_dotenv()



def hub_extra_body() -> dict | None:
    """Extra request fields for the LLM hub. With LLMHUB_NO_CACHE=1 the hub (a LiteLLM proxy) is
    asked for a fresh answer instead of the one it stored for the same request, so test runs see
    the model's run-to-run variation (and a retry does not get the same failed answer back).
    Off by default: production behaves as before."""
    if os.getenv("LLMHUB_NO_CACHE", "").strip().lower() in ("1", "true", "yes"):
        return {"cache": {"no-cache": True}}
    return None


llm = ChatOpenAI(
    model=os.getenv("LLMHUB_MODEL"),
    base_url=os.getenv("LLMHUB_ENDPOINT"),
    api_key=os.getenv("LLMHUB_KEY"),
    timeout=240,
    max_tokens=10000,
    temperature=0,
    extra_body=hub_extra_body(),
)

APP_DIR = Path(__file__).resolve().parent
# The prompt that ships with the code: /app/data/prompt.txt in the image (app/ is copied to /app,
# data/ to /app/data), data/prompt.txt next to app/ in a checkout. The old default "prompt.txt"
# (relative to the working directory) existed in neither place (NLP19).
DEFAULT_PROMPT_FILES = (APP_DIR / "data" / "prompt.txt", APP_DIR.parent / "data" / "prompt.txt")


def prompt_file() -> Path:
    """PROMPT_FILE when set, else the prompt that ships with the code."""
    configured = os.environ.get("PROMPT_FILE", "").strip()
    if configured:
        return Path(configured)
    for candidate in DEFAULT_PROMPT_FILES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no prompt: set PROMPT_FILE or add one of {[str(p) for p in DEFAULT_PROMPT_FILES]}")


PROMPT_FILE = prompt_file()
SYSTEM_PROMPT = PROMPT_FILE.read_text(encoding="utf-8")
PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
# Which prompt answers is visible in the log at start, in /health and in every log record (INF6).
logger.info(f"System prompt {PROMPT_FILE} sha256 {PROMPT_SHA256}")


@dataclass
class LLMHubResponse:
    """Minimal response wrapper returned by LLMHubInference.generate()."""

    content: object
    status_code: int = 200


async def query(sentence: str, environment: str) -> LLMHubResponse:
    """
    Args:
        sentence (str): The user sentence to process.
        environment (str): Execution environment indicator (e.g., "dev", "prod").

    Returns:
        LLMHubResponse: Wrapper with model text on success (200)
            or an error string on failure (400).
    """
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"SENTENCE: {sentence}\n\nOUTPUT:"),
    ]

    response = await llm.ainvoke(messages)
    return LLMHubResponse(content=response.content, status_code=200)


class LLMHubInference:
    """
    Thin wrapper around a LLM Hub generation endpoint.

    Provides:
      - request construction and dispatch
      - extraction of the structured model output
      - adaptation into the final IMR graph shape
    """

    model_id = os.getenv("LLMHUB_MODEL")
    prompt_file = PROMPT_FILE
    prompt_sha256 = PROMPT_SHA256

    async def generate(self, sentence: str, environment: str) -> LLMHubResponse:
        """
        Generate a structured IMR using the LLM endpoint.

        Args:
            sentence (str): Input sentence to process.
            environment (str): Execution environment indicator (e.g., "dev", "prod").

        Returns:
            LLMHubResponse: Wrapper with IMROutput on success or error string on failure.
        """
        return await query(sentence, environment)

    def get_raw_output(self, response: LLMHubResponse) -> str:
        """
        Extract the IMROutput from the response wrapper.

        Args:
            response (LLMHubResponse): Response wrapper returned by `generate`.

        Returns:
            str: The content string from the LLM response.
        """
        return response.content

    async def adopt(self, raw_response: str) -> dict:
        # The model's answer is made from what the user typed: logged only with the agreement.
        if log_consent.text_allowed.get():
            logger.debug(f"Raw LLMHub response: {raw_response}")
        result = validate_and_fix_yaml(raw_response)
        result = await adopt_generation(result)
        return result


if __name__ == "__main__":
    import asyncio

    async def main():
        output = await query(
            'find all bars that are called "trink" that are close to a kiosk in bonn',
            environment="dev",
        )
        print(output)

    asyncio.run(main())
