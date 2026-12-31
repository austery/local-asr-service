"""Check local corpus files, score saved responses, or measure an isolated gateway."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from examples.corpus import CORPUS, Meeting, alimeeting, ami
from examples.gateway import LOCAL_MODELS, choose_model, gateway, private_run, transcribe
from examples.meeting_metrics import score
from src.core.model_registry import MOSS_MODEL_ALIAS, moss_policy, validate_moss_duration


def load_meetings(corpus: str, root: Path, name: str | None) -> list[Meeting]:
    if corpus == "alimeeting":
        keys = list(CORPUS["alimeeting"])
        loader = alimeeting
    else:
        keys = list(CORPUS["ami"])
        loader = ami
    if name and name not in keys:
        raise ValueError(f"Unknown meeting. Choose from {', '.join(keys)}.")
    return [loader(root, key) for key in ([name] if name else keys)]


def _language(meeting: Meeting) -> str:
    return "zh" if isinstance(meeting.reference, list) else "en"


def read_saved(meeting: Meeting, folder: Path) -> dict[str, object]:
    saved = json.loads((folder / f"{meeting.name}.json").read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("input_sha256") != meeting.sha256:
        raise ValueError(f"Saved input digest does not match {meeting.name}.")
    response = saved.get("response")
    if not isinstance(response, dict):
        raise ValueError("Missing saved response.")
    model = response.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing saved model identity.")
    choose_model(_language(meeting), model)
    return {"model": model, **score(meeting, response)}


async def measure(
    meetings: list[Meeting], port: int, *, model: str | None = None
) -> dict[str, object]:
    requests = [(m, choose_model(_language(m), model)) for m in meetings]
    for m, alias in requests:
        if alias == MOSS_MODEL_ALIAS:
            validate_moss_duration(m.duration, moss_policy(_language(m)))
    results: dict[str, object] = {}
    async with gateway(port) as client:
        output = private_run("meetings-")
        print(f"Private responses: {output}", flush=True)
        for meeting, alias in requests:
            start = time.perf_counter()
            try:
                body = await transcribe(
                    client, meeting.audio, alias, _language(meeting), "verbose_json"
                )
                elapsed = time.perf_counter() - start
                response = json.loads(body)
                saved = {"input_sha256": meeting.sha256, "response": response}
                (output / f"{meeting.name}.json").write_text(
                    json.dumps(saved, ensure_ascii=False, allow_nan=False), encoding="utf-8"
                )
                results[meeting.name] = {
                    "model": alias,
                    "http_s": elapsed,
                    "http_rtf": elapsed / meeting.duration,
                    **score(meeting, response),
                }
            except (httpx.HTTPError, OSError, ValueError) as exc:
                results[meeting.name] = {"model": alias, "failed": type(exc).__name__}
                raise
            finally:
                (output / "summary.json").write_text(
                    json.dumps(results, indent=2, allow_nan=False) + "\n"
                )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["alimeeting", "ami"])
    parser.add_argument("root", type=Path, help="See docs/reproduce.md for the corpus layout")
    parser.add_argument("--meeting", help="Only check one meeting ID")
    parser.add_argument("--model", choices=sorted(LOCAL_MODELS), help="Local alias for --port")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--port", type=int, help="Send to a dedicated test gateway on loopback")
    mode.add_argument("--saved", type=Path, help="Rescore private response files offline")
    args = parser.parse_args()
    if args.model and args.port is None:
        parser.error("--model requires --port. Saved responses already contain the model name.")
    try:
        meetings = load_meetings(args.corpus, args.root, args.meeting)
        results: dict[str, object]
        if args.port is not None:
            results = asyncio.run(measure(meetings, args.port, model=args.model))
        elif args.saved:
            results = {m.name: read_saved(m, args.saved) for m in meetings}
        else:
            results = {
                m.name: {"duration_s": m.duration, "input_sha256": m.sha256} for m in meetings
            }
        print(json.dumps(results, indent=2, allow_nan=False))
    except (OSError, ValueError, httpx.HTTPError) as exc:
        parser.exit(1, f"Meeting check failed: {exc}\n")


if __name__ == "__main__":
    main()
