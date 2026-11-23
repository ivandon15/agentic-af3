from pathlib import Path

from agent.run_with_llm_profile import _profile_environment


def test_selects_commented_openai_profile(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_BASE_URL=https://deepseek.example/v1\n"
        "OPENAI_API_KEY=deepseek-key\n"
        "AGENT_MODEL=deepseek-v4-flash\n"
        "# OPENAI_BASE_URL=https://openai.example/v1\n"
        "# OPENAI_API_KEY=\"openai-key\"\n"
        "# AGENT_MODEL=gpt-5.6-luna\n"
        "AGENT_MAX_TOKENS=100\n"
    )
    selected = _profile_environment("gpt-luna", env_file)
    assert selected["OPENAI_BASE_URL"] == "https://openai.example/v1"
    assert selected["OPENAI_API_KEY"] == "openai-key"
    assert selected["AGENT_MODEL"] == "gpt-5.6-luna"
    assert selected["OPENAI_USE_RESPONSES_API"] == "1"
    assert selected["AGENT_MAX_TOKENS"] == "100"


def test_selects_commented_anthropic_profile(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# ANTHROPIC_BASE_URL=https://api.kimi.example/coding\n"
        "# ANTHROPIC_API_KEY=kimi-key\n"
        "# AGENT_MODEL=k3\n"
    )
    selected = _profile_environment("kimi-k3", env_file)
    assert selected == {
        "ANTHROPIC_BASE_URL": "https://api.kimi.example/coding",
        "ANTHROPIC_API_KEY": "kimi-key",
        "AGENT_MODEL": "k3",
    }


def test_selects_commented_glm_profile(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_BASE_URL=https://deepseek.example/v1\n"
        "OPENAI_API_KEY=deepseek-key\n"
        "AGENT_MODEL=deepseek-v4-flash\n"
        "# OPENAI_BASE_URL=https://glm.example/v1\n"
        "# OPENAI_API_KEY=glm-key\n"
        "# AGENT_MODEL=glm-5.3-flash\n"
    )
    selected = _profile_environment("glm", env_file)
    assert selected == {
        "OPENAI_BASE_URL": "https://glm.example/v1",
        "OPENAI_API_KEY": "glm-key",
        "AGENT_MODEL": "glm-5.3-flash",
        "OPENAI_REASONING_EFFORT": "high",
    }


def test_selects_commented_qwen_profile(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_BASE_URL=https://deepseek.example/v1\n"
        "OPENAI_API_KEY=deepseek-key\n"
        "AGENT_MODEL=deepseek-v4-flash\n"
        "# OPENAI_BASE_URL=https://aliyun.example/compatible-mode/v1\n"
        "# OPENAI_API_KEY=qwen-key\n"
        "# AGENT_MODEL=qwen3.8-27b\n"
    )
    selected = _profile_environment("qwen", env_file)
    assert selected == {
        "OPENAI_BASE_URL": "https://aliyun.example/compatible-mode/v1",
        "OPENAI_API_KEY": "qwen-key",
        "AGENT_MODEL": "qwen3.8-27b",
        "OPENAI_REASONING_EFFORT": "medium",
    }
