import asyncio
import os
import re
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import httpx
from adopt_generation import AdoptFuncError, TagSearchError, close_tag_search_client
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import disk_limit
import health as health_checks
from health import run_health_checks
from imr_check import SCHEMA as IMR_SCHEMA, imr_problem
import log_consent
import service_auth
from llmhub_inference import LLMHubInference
from loguru import logger
from pydantic import BaseModel
from pymongo import MongoClient
from pymongo.errors import OperationFailure
from yaml_parser import ModelOutputError

load_dotenv()

app = FastAPI()
# A down database is noticed after 5 s, not the driver's 30 s: a background record write holds a
# thread that long, and /health reads the store's size (as the frontend does, session 23).
client = MongoClient(os.getenv("MONGO_URI"),
                     serverSelectionTimeoutMS=int(os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "5000")))
db = client[os.getenv("MONGO_DB_NAME")]
collection = db[os.getenv("MONGO_COLLECTION_NAME")]

# Records are kept with no expiry until the store reaches LOG_DISK_LIMIT; then the oldest are deleted
# first (disk_limit.py; the user's decision I). NLP_RECORD_TTL_DAYS stays as an optional extra: set,
# MongoDB also deletes a record that many days after its createdAt (a TTL index). Unset (the
# default) there is no expiry.
RECORD_TTL_DAYS = os.getenv("NLP_RECORD_TTL_DAYS", "").strip()


def check_record_ttl(days: str) -> None:
    """A junk, zero or negative NLP_RECORD_TTL_DAYS stops the start (as LOG_DISK_LIMIT does)
    instead of being logged and then ignored."""
    if not days:
        return
    try:
        seconds = int(float(days) * 86400)
    except (ValueError, OverflowError):
        raise ValueError(f"NLP_RECORD_TTL_DAYS={days!r} is not a number of days; unset it to keep records") from None
    if seconds <= 0:
        raise ValueError(f"NLP_RECORD_TTL_DAYS={days!r} must be more than 0; unset it to keep records")


check_record_ttl(RECORD_TTL_DAYS)
DISK_LIMIT = disk_limit.limit_from_env()  # junk, zero or negative stops the start (ValueError)
pruner = disk_limit.StorePruner(collection, DISK_LIMIT)

# How long an answer waits for its record to be written (seconds). The write goes on in the
# background after that: a database that does not answer (the driver waits 30 s to pick a server)
# never holds up the answer.
LOG_WAIT_SECONDS = float(os.getenv("LOG_WAIT_SECONDS", "0.25"))
_background: set = set()


def ensure_record_ttl(target, days: str) -> bool:
    """Create (or change) the TTL index on createdAt when days is set; never raises. A changed
    number of days is applied with collMod (createIndex alone fails with IndexOptionsConflict and
    the old expiry silently stayed). Zero or fewer days would make MongoDB delete every record
    about a minute after it is written: refused."""
    if not days:
        return False
    try:
        seconds = int(float(days) * 86400)
        if seconds <= 0:
            raise ValueError("NLP_RECORD_TTL_DAYS must be more than 0; unset it to keep records")
        try:
            target.create_index("createdAt", expireAfterSeconds=seconds, name="createdAt_ttl")
        except OperationFailure as exc:
            if exc.code not in (85, 86):  # IndexOptionsConflict, IndexKeySpecsConflict
                raise
            # An index on createdAt is there already: the TTL index of an earlier start (change
            # its days by its own name), or the plain createdAt_1 that an unset setting left (M8
            # review: set, unset, set again kept the plain one and nothing expired). MongoDB keeps
            # one index per key, so the plain one makes way for the TTL index.
            existing = [i for i in target.list_indexes() if list(i.get("key", {})) == ["createdAt"]]
            ttl = next((i for i in existing if "expireAfterSeconds" in i), None)
            if ttl is not None:
                target.database.command("collMod", target.name,
                                        index={"name": ttl["name"], "expireAfterSeconds": seconds})
            else:
                for index in existing:
                    target.drop_index(index["name"])
                target.create_index("createdAt", expireAfterSeconds=seconds, name="createdAt_ttl")
                logger.info("NLP_RECORD_TTL_DAYS is set: the plain createdAt index became the expiry index")
        return True
    except Exception as exc:  # noqa: BLE001 - logging must not stop the service
        logger.error(f"Could not set the record expiry ({days} days): {exc}")
        return False


def ensure_created_at_index(target, days: str) -> str:
    """The index on `createdAt` the pruning sorts by (M7 review: without it every batch of the
    prune read the whole largest store), and no expiry left behind when the setting is unset.

    TTL set: the TTL index is itself an index on createdAt, so the sort uses it; nothing to add.
    TTL unset: a TTL index that an earlier start made would go on deleting records against the
    README ("unset = no expiry"), so it is dropped (with a log line) and a plain index takes its
    place. Never raises; returns "ttl", "plain" or "failed" (for the tests and the log)."""
    if days:
        return "ttl"
    try:
        for index in target.list_indexes():
            if "expireAfterSeconds" in index and list(index.get("key", {})) == ["createdAt"]:
                target.drop_index(index["name"])
                logger.warning(f"NLP_RECORD_TTL_DAYS is unset: dropped the expiry index {index['name']} "
                               f"({index['expireAfterSeconds']} s); records are no longer deleted by age")
        target.create_index("createdAt", name="createdAt_1")
        return "plain"
    except Exception as exc:  # noqa: BLE001 - logging must not stop the service
        logger.error(f"Could not make the createdAt index: {exc}")
        return "failed"


@app.on_event("startup")
async def record_expiry() -> None:
    problem = service_auth.startup_problem()
    if problem:
        raise RuntimeError(problem)
    if RECORD_TTL_DAYS:
        await asyncio.to_thread(ensure_record_ttl, collection, RECORD_TTL_DAYS)
    # in the background: building an index on a large store must not hold up the start
    task = asyncio.ensure_future(asyncio.to_thread(ensure_created_at_index, collection, RECORD_TTL_DAYS))
    _background.add(task)
    task.add_done_callback(_background.discard)


@app.on_event("shutdown")
async def close_clients() -> None:
    await close_tag_search_client()

# Routes that need no token: the health check (an uptime checker has no credentials; it exposes no data).
OPEN_PATHS = ("/health", "/live")


@app.middleware("http")
async def require_service_token(request: Request, call_next):
    """Every route but /health needs the service token (FE1, NLP6); a monitor token is read-only
    and the one route here (a transformation) changes nothing but the request log."""
    if request.method != "OPTIONS" and request.url.path not in OPEN_PATHS:
        try:
            claims = service_auth.authorize(request.headers)
        except service_auth.ServiceTokenError as exc:
            return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content={
                "status": "error", "errorType": "unauthenticated", "message": f"unauthenticated: {exc}"})
        request.state.caller = claims["sub"]
        request.state.scope = claims.get("scope")
    return await call_next(request)


origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Response(BaseModel):
    """
    Response model returned by the `/transform-sentence-to-imr` endpoint.

    Attributes:
        timestamp (str): Time when the inference was made.
        imr (Dict): The final IMR (intermediate representation) result.
        inputSentence (str): The input sentence as the user wrote it.
        status (str): Status of the request (e.g., 'success', 'error').
        rawOutput (object): Raw model output before adaptation.
        modelVersion (str): Identifier for which model was used.
        error (Optional[str]): Optional error message (only present on error).
        prompt (Optional[str]): Optional prompt sent to the model.
        warnings (List[Dict]): What the user should be told about the search, e.g. an object
            left out because no OSM tags were found for it ({"type": "objectDropped", "name",
            "relationsDropped", "message"}); empty when nothing was left out.
    """

    timestamp: str
    imr: Dict
    display: List[Dict]
    warnings: List[Dict] = []
    inputSentence: str
    rawOutput: object
    status: str
    modelVersion: str
    error: Optional[str] = None
    prompt: Optional[str] = None


class HTTPErrorResponse(BaseModel):
    """
    Response model returned in case of an HTTP error.

    Attributes:
        message (str): Description of the error.
        status (str): Error status indicator (e.g., 'error').
    """

    message: str
    status: str


class RequestBody(BaseModel):
    """
    Expected request body for the `/transform-sentence-to-imr` endpoint.

    Attributes:
        sentence (str): Sentence to be processed by the model.
        model (str): Model key to use ('llmhub', the LLM hub).
        username (str): Username of the requester.
        environment (str): Execution environment (e.g., dev, prod).
    """

    sentence: str
    model: str
    username: str
    environment: str


# What one request may hold (NLP15): the sentence goes to the LLM hub and into the logs, the
# other fields into the logs. A model is only ever one of MODEL_INFERENCES' keys (checked below).
MAX_SENTENCE_CHARS = int(os.getenv("MAX_SENTENCE_CHARS", "2000"))
MAX_FIELD_CHARS = 128


def input_problem(body: "RequestBody") -> Optional[str]:
    """Why the request is refused before the model is asked, or None."""
    if len(body.sentence) > MAX_SENTENCE_CHARS:
        return f"the sentence has {len(body.sentence)} characters, at most {MAX_SENTENCE_CHARS} are read"
    for name in ("model", "username", "environment"):
        if len(getattr(body, name)) > MAX_FIELD_CHARS:
            return f"{name} has more than {MAX_FIELD_CHARS} characters"
    return None


MONITOR_USER = "monitor"


def username_of(request: Optional[Request], body: "RequestBody") -> str:
    """The name the record carries: the monitor's calls (a token with the scope `monitor`, or the
    subject `monitor`) are always recorded as `monitor`, whatever the body says, so the analytics can
    leave them out (session 23b; by the scope too since 27a: a monitor token minted with another
    subject is still the monitor's)."""
    state = getattr(request, "state", None)
    monitor = getattr(state, "caller", None) == MONITOR_USER or getattr(state, "scope", None) == MONITOR_USER
    return MONITOR_USER if monitor else body.username


@app.get("/health")
async def health() -> JSONResponse:
    """
    Report whether this service can actually do its job.

    Returns 200 while every critical dependency answers and 503 otherwise, so
    an uptime check needs no body parsing, while the body names each
    dependency with its latency so an alert can say what broke.

    Unlike /docs, this exercises the dependencies a transformation needs, and
    performs no inference, so it is cheap enough to poll continuously.
    """
    report, healthy = await run_health_checks(client)
    # The disk use of the store that keeps records, read only (for the monitor, session 23b); it
    # never changes the status: a full store prunes itself.
    try:
        report["stores"] = [await asyncio.wait_for(asyncio.to_thread(pruner.status), timeout=health_checks.TIMEOUT_SECONDS)]
    except asyncio.TimeoutError:
        report["stores"] = [{"store": collection.name, "error": "the store's size did not come in time"}]
    # Which prompt this instance answers with (INF6: the server mounted its own over the image's).
    inference = MODEL_INFERENCES["llmhub"]
    report["prompt"] = {"file": str(inference.prompt_file), "sha256": inference.prompt_sha256}
    return JSONResponse(
        content=report,
        status_code=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
    )


@app.get("/live")
async def live() -> JSONResponse:
    """The process answers (always 200 while it runs): no dependency is asked. /health asks the LLM
    hub, the tag search and MongoDB and is 503 when a critical one fails, which is what a monitor
    wants to see; a restart check (a container's liveness) should use this, so a hub that is
    down does not restart a service that restarting cannot help."""
    return JSONResponse(content={"status": "ok"}, status_code=status.HTTP_200_OK)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    Custom handler for HTTP exceptions.

    Args:
        request (Request): Incoming HTTP request (not used directly).
        exc (HTTPException): The raised HTTP exception.

    Returns:
        JSONResponse: A structured JSON error response with the exception's own status (every
        error used to become a 400, so an outage looked like bad input, NLP23).
    """
    response_model = HTTPErrorResponse(status="error", message=str(exc.detail))
    json_compatible_item_data = jsonable_encoder(response_model)
    return JSONResponse(
        status_code=exc.status_code,
        content=json_compatible_item_data,
    )


# The T5, Llama and SageMaker paths were removed (NLP25): production has used the LLM hub since
# August 2026, the last T5 request was logged in September 2024.
MODEL_INFERENCES = {
    "llmhub": LLMHubInference(),
}

# Fail fast (session 23): the model is asked at most MAX_RETRIES times (3), only while it has not
# answered, and the whole request stops after REQUEST_BUDGET_SECONDS (45), so the frontend's abort
# at 50 s and its 60 s limit are never the first to fire. Once the model has answered, a conversion
# error is final: it was retried 10 times with growing waits (about 8.5 minutes) for an error that
# a retry cannot change.
def positive_setting(name: str, default: str, kind=float, minimum: float = 0):
    """A number setting above `minimum` (a whole number when kind is int); junk or too small stops
    the start with a clear message (27a: MAX_RETRIES=0 gave "failed after 0 attempts" on every
    request, and junk ended as a bare ValueError)."""
    raw = os.environ.get(name, "").strip() or default
    try:
        value = kind(raw)
    except (ValueError, OverflowError):
        raise ValueError(f"{name}={raw!r} is not a {'whole ' if kind is int else ''}number") from None
    if not value > minimum or value != value or value == float("inf"):
        raise ValueError(f"{name}={raw!r} must be above {minimum:g}" + (" (1 is one attempt)" if name == "MAX_RETRIES" else ""))
    return value


MAX_RETRIES = positive_setting("MAX_RETRIES", "3", int, 0)
REQUEST_BUDGET_SECONDS = positive_setting("REQUEST_BUDGET_SECONDS", "45", float, 0)


def hub_refused(error: Exception) -> bool:
    """True when the hub answered with a 4xx that asking again cannot change (a rejected request, a
    wrong key, an unknown model): not retried. 408 and 429 (too many requests) may pass."""
    code = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    return isinstance(code, int) and 400 <= code < 500 and code not in (408, 429)


def failure_kind(stage: str, error: Exception) -> tuple:
    """The status and errorType of a request that failed after its retries (NLP23, INF17).

    503 modelUnavailable: the LLM hub did not answer (or not with 200); 503 tagSearchUnavailable:
    the tag search did not (it failed, answered something that is not JSON, or SEARCH_ENDPOINT is
    not set); 502 modelOutputInvalid: the model's answer could not be read or does
    not describe a search; 500 conversionFailed: anything else, a bug of this service. All four
    are 5xx, so the frontend records them (it records 5xx only); they all were a 400.
    """
    if stage == "model":
        return status.HTTP_503_SERVICE_UNAVAILABLE, "modelUnavailable"
    if isinstance(error, TimeoutError):
        # the budget ran out while the answer was being converted (tag search, distances): not a bug
        return status.HTTP_504_GATEWAY_TIMEOUT, "conversionTimeout"
    if isinstance(error, (httpx.HTTPError, TagSearchError)):
        return status.HTTP_503_SERVICE_UNAVAILABLE, "tagSearchUnavailable"
    if isinstance(error, (ModelOutputError, AdoptFuncError)):
        return status.HTTP_502_BAD_GATEWAY, "modelOutputInvalid"
    return status.HTTP_500_INTERNAL_SERVER_ERROR, "conversionFailed"


async def log_to_mongodb(document: dict) -> None:
    """
    Persist an inference result (or failure) to MongoDB.

    Runs the blocking pymongo insert in a thread so the async handler is not stalled. Failures
    are logged but never propagated, so a MongoDB outage cannot break the inference response.
    After the insert the store is pruned when it is over its disk limit (at most every
    LOG_PRUNE_INTERVAL_SECONDS), still in the background.

    Args:
        document (dict): The document to insert into the collection.
    """
    try:
        await asyncio.to_thread(collection.insert_one, dict(document))
    except Exception as e:
        logger.error(f"Failed to log inference result to MongoDB: {e}")
        return
    try:
        await asyncio.to_thread(pruner.after_write)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Pruning the request records failed: {e}")


async def record(document: dict, consent: bool) -> None:
    """Store a request record with text only for users who agreed (log_consent.py). The write is
    a background task; the answer waits for it at most LOG_WAIT_SECONDS (so a normal write is
    done when the answer goes out, and a database that is down costs a quarter of a second)."""
    task = asyncio.ensure_future(log_to_mongodb(log_consent.scrub(document, consent)))
    _background.add(task)
    task.add_done_callback(_background.discard)
    await asyncio.wait({task}, timeout=LOG_WAIT_SECONDS)


REQUEST_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def request_id_of(request: Optional[Request]) -> Optional[str]:
    """The caller's X-Request-ID when it is a sane id (the frontend sends one per request, its
    error and request records carry the same), else None (INF25)."""
    if request is None:
        return None
    sent = request.headers.get("x-request-id")
    return sent if sent and REQUEST_ID.match(sent) else None


def record_fields(model: str, request_id: Optional[str] = None) -> dict:
    """What every log record carries besides its result (NLP11, NLP27): the time as a real UTC
    date (`createdAt`; `timestamp` stays the local text the analytics export reads), the model
    the hub ran (`modelId`; `modelVersion` is only the path, "llmhub"), the sha256 of the
    system prompt (`promptSha256`), so a record says which prompt answered, and the caller's
    request id (`requestId`), which joins it with the frontend's records (INF25)."""
    inference = MODEL_INFERENCES.get(model)
    return {
        "createdAt": datetime.now(timezone.utc),
        "modelId": getattr(inference, "model_id", None),
        "promptSha256": getattr(inference, "prompt_sha256", None),
        "requestId": request_id,
    }


async def imr_invalid_response(sentence, model, username, raw_output, imr, problem, warnings=(),
                               request_id=None, consent=False):
    """A 422 for a final IMR that does not fit the IMR schema; logged with the model output and
    the warnings of the conversion (what was left out), as a success is."""
    warnings = list(warnings)
    message = f"imrInvalid: the model's search does not fit {IMR_SCHEMA['$id']}: {problem}"
    # The problem can quote a name the user typed: the log line has it only with the agreement.
    logger.error(message if log_consent.stores_text(consent) else "imrInvalid")
    await record(
        {
            "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S%z}",
            "inputSentence": sentence,
            "imr": imr,
            "rawOutput": raw_output,
            "modelVersion": model,
            "status": "error",
            "errorType": "imrInvalid",
            "error": message,
            "warnings": warnings,
            "username": username,
            **record_fields(model, request_id),
        },
        consent,
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=jsonable_encoder(
            {"status": "error", "errorType": "imrInvalid", "message": message, "imr": imr,
             "rawOutput": raw_output, "warnings": warnings}
        ),
    )


@app.post(
    "/transform-sentence-to-imr",
    response_model=Response,
    status_code=status.HTTP_200_OK,
)
async def transform_sentence_to_imr(body: RequestBody, request: Request = None):
    """
    Transforms an input sentence into an intermediate representation (IMR)
    using the specified model ('llmhub').

    Asks the model up to MAX_RETRIES times (3) while it has not answered, with exponential backoff,
    and stops after REQUEST_BUDGET_SECONDS (45) in all. Once the model has answered, a conversion
    error is answered at once, not retried.

    Args:
        body (RequestBody): Request payload containing input sentence,
            model name, username, and environment.

    The final IMR is checked against the IMR schema (imr_check.py) before it is sent on; one
    that does not fit is answered at once with a 422 (errorType "imrInvalid", the reason, the
    IMR and the model output), without retries.

    Returns:
        dict: A dictionary with the inference result and metadata.

    Raises:
        HTTPException: If all retries are exhausted without a 200 response.
    """
    # As the user wrote it: lowercasing lost the case of names and broke the Turkish İ (NLP14).
    sentence = body.sentence
    request_id = request_id_of(request)
    # The user's agreement to store what they type (no header: no); the debug log reads it too.
    consent = log_consent.consent_of(request.headers if request is not None else None)
    log_consent.text_allowed.set(log_consent.stores_text(consent))
    log_consent.consent_version.set(log_consent.version_of(request.headers if request is not None else None))
    too_big = input_problem(body)
    if too_big:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={
            "status": "error", "errorType": "invalidInput", "message": f"invalidInput: {too_big}"})
    if body.model not in MODEL_INFERENCES:
        # A model this service does not have: no use retrying (it raised a KeyError, retried).
        # Logged like every other request (INF25): the frontend's old default "t5" got this
        # answer, and no record showed the prompts it lost.
        message = f"unknownModel: '{body.model}' is not one of {sorted(MODEL_INFERENCES)}"
        logger.error(message)
        await record({
            "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S%z}",
            "inputSentence": sentence,
            "modelVersion": body.model,
            "status": "error",
            "errorType": "unknownModel",
            "error": message,
            "username": username_of(request, body),
            **record_fields(body.model, request_id),
        }, consent)
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={
            "status": "error", "errorType": "unknownModel", "message": message})
    environment = body.environment
    model = body.model
    username = username_of(request, body)

    last_error: Exception | None = None
    last_stage = "model"
    last_raw_output = None
    started = time.monotonic()
    attempts_made = 0

    def time_left() -> float:
        return REQUEST_BUDGET_SECONDS - (time.monotonic() - started)

    for attempt in range(1, MAX_RETRIES + 1):
        attempts_made = attempt
        stage = "model"
        raw_output = None
        try:
            # The whole attempt (the model, then the conversion) runs inside what is left of the
            # budget; a model that hangs is stopped by the hub timeout and by this.
            response = await asyncio.wait_for(
                MODEL_INFERENCES[model].generate(sentence, environment), timeout=max(0.1, time_left()))

            if response.status_code == status.HTTP_200_OK:
                raw_output = MODEL_INFERENCES[model].get_raw_output(response)
                stage = "convert"
                adopted_result = await asyncio.wait_for(
                    MODEL_INFERENCES[model].adopt(raw_output), timeout=max(0.1, time_left()))

                problem = imr_problem(adopted_result["imr"])
                if problem is not None:
                    # The answer would fail at the query API anyway: say why now, and do not
                    # retry a model answer that was read without an error.
                    return await imr_invalid_response(
                        sentence, model, username, raw_output, adopted_result["imr"], problem,
                        adopted_result.get("warnings", []), request_id, consent,
                    )

                logger.info(f"Endpoint attempt {attempt} succeeded.")
                warnings = adopted_result.get("warnings", [])
                for warning in warnings:
                    # The message names what the user typed: only with the agreement.
                    logger.warning(f"Left out of the search: {warning.get('message')}"
                                   if log_consent.stores_text(consent)
                                   else f"Left out of the search: {warning.get('type')}")
                model_result = {
                    "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S%z}",
                    "inputSentence": sentence,
                    "imr": adopted_result["imr"],
                    "display": adopted_result["display"],
                    "warnings": warnings,
                    "rawOutput": raw_output,
                    "modelVersion": model,
                    "status": "success",
                    "username": username,
                }
                await record({**model_result, **record_fields(model, request_id),
                              "attempts": attempt}, consent)
                return model_result

            raise Exception(
                f"Model returned status {response.status_code} on attempt {attempt}."
            )

        except asyncio.TimeoutError:
            last_error = TimeoutError(f"no answer within the request budget of {REQUEST_BUDGET_SECONDS:g} s")
            last_stage = stage
            last_raw_output = raw_output if raw_output is not None else last_raw_output
            logger.warning(f"Endpoint attempt {attempt}/{MAX_RETRIES} ran out of time.")
            break
        except Exception as e:
            last_error = e
            last_stage = stage
            last_raw_output = raw_output if raw_output is not None else last_raw_output
            if stage == "convert":
                # The model has answered: its answer is converted the same way every time, so a
                # retry only costs the user the waiting (it was 10 tries, about 8.5 minutes).
                logger.warning(
                    f"Conversion failed, not retried: "
                    f"{e if log_consent.stores_text(consent) else type(e).__name__}")
                break
            wait = 2 ** (attempt - 1)  # 1s, 2s, 4s
            # The error can quote the model's answer: its text only with the agreement.
            logger.warning(
                f"Endpoint attempt {attempt}/{MAX_RETRIES} failed: "
                f"{e if log_consent.stores_text(consent) else type(e).__name__}. "
                f"Retrying in {wait}s..."
            )
            if hub_refused(e):
                logger.warning("The hub refused the request (4xx): not retried.")
                break
            if attempt >= MAX_RETRIES or time_left() <= wait:
                break
            await asyncio.sleep(wait)

    code, error_type = failure_kind(last_stage, last_error)
    message = f"{error_type}: failed after {attempts_made} attempt{'s' if attempts_made != 1 else ''}. Last error: {last_error}"
    logger.error(message if log_consent.stores_text(consent)
                 else f"{error_type}: failed after {attempts_made} attempts ({type(last_error).__name__})")
    await record(
        {
            "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S%z}",
            "inputSentence": sentence,
            "modelVersion": model,
            "status": "error",
            "errorType": error_type,
            "error": message,
            "username": username,
            # the last answer the model gave, so a failure can be read again (NLP11)
            "rawOutput": last_raw_output,
            "attempts": attempts_made,
            **record_fields(model, request_id),
        },
        consent,
    )
    return JSONResponse(status_code=code, content={"status": "error", "errorType": error_type,
                                                   "message": message})
