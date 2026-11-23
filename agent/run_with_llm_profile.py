"""Run an agent command with one provider profile selected from the repo .env."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).parent.parent
PROFILE_MODELS = {
    "gpt-luna": "gpt-5.6-luna",
    "glm": "glm-5.3-flash",
    "kimi-k3": "k3",
    "qwen": "qwen3.8-27b",
}


def _read_assignments(path: Path) -> list[tuple[bool, str, str]]:
    assignments = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        commented = stripped.startswith("#")
        candidate = stripped[1:].strip() if commented else stripped
        if "=" not in candidate:
            continue
        key, value = candidate.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key.endswith("API_KEY"):
            value = value.strip("'\"")
        if key.replace("_", "").isalnum():
            assignments.append((commented, key, value))
    return assignments


def _profile_environment(profile: str, source: Path) -> dict[str, str]:
    assignments = _read_assignments(source)
    model = PROFILE_MODELS[profile]
    model_indices = [i for i, (_, key, value) in enumerate(assignments)
                     if key == "AGENT_MODEL" and value == model]
    if len(model_indices) != 1:
        raise ValueError(f"Expected exactly one AGENT_MODEL={model} in {source}")

    selected = {}
    for _, key, value in assignments[:model_indices[0] + 1][::-1]:
        if key in {"OPENAI_BASE_URL", "OPENAI_API_KEY",
                   "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "AGENT_MODEL"}:
            selected.setdefault(key, value)
        if key == "AGENT_MODEL" and value != model:
            break
    selected["AGENT_MODEL"] = model
    if profile == "gpt-luna":
        selected["OPENAI_USE_RESPONSES_API"] = "1"
        # GPT-5.6 Luna uses the Responses API.  Pass the effort setting through
        # to llm_client, which maps it to reasoning={"effort": ...}.
        selected["OPENAI_REASONING_EFFORT"] = "high"
    elif profile == "glm":
        selected["OPENAI_REASONING_EFFORT"] = "high"
    elif profile == "qwen":
        selected["OPENAI_REASONING_EFFORT"] = "medium"

    for _, key, value in assignments:
        if key.startswith("AGENT_") and key != "AGENT_MODEL":
            selected[key] = value

    required_key = "ANTHROPIC_API_KEY" if "ANTHROPIC_BASE_URL" in selected else "OPENAI_API_KEY"
    if required_key not in selected:
        raise ValueError(f"Profile {profile} has no {required_key} in {source}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILE_MODELS), required=True)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required after --")

    profile_env = _profile_environment(args.profile, args.env_file)
    with tempfile.NamedTemporaryFile("w", prefix=f"agent-{args.profile}-", suffix=".env") as handle:
        for key, value in profile_env.items():
            handle.write(f"{key}={value}\n")
        handle.flush()
        env = os.environ.copy()
        env["AGENT_ENV_FILE"] = handle.name
        return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
