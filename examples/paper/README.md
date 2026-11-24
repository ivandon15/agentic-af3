# Paper run configurations

Supply a case file and prepared AF3 input. Use the native-contact prior for
Hard107 and the transferred site for Natural64. Keep the case's
`scoring.max_clash_frac` at 0.30 and `sar_weights` empty for the paper's
three-objective workflow. Set your LLM provider and model separately.
The recorded model aliases are `deepseek-v4-flash`, `gpt-5.6-luna` and
`qwen3.8-27b`. The GPT configuration uses `OPENAI_USE_RESPONSES_API=1`
and `OPENAI_REASONING_EFFORT=high`. Qwen requests `medium` reasoning effort.

| Config | Settings per round | Workflow |
| --- | --- | --- |
| [hard107-deepseek.json](hard107-deepseek.json) | 2 optimization + 6 exploration | Hard107 DeepSeek |
| [hard107-gpt-qwen.json](hard107-gpt-qwen.json) | 4 optimization + 4 exploration | Hard107 GPT or Qwen |
| [natural64.json](natural64.json) | 2 optimization + 6 exploration | Natural64 |

Each configuration runs five rounds on two seeds with one sample per
setting and seed. The 200 steps are the default for a setting. The agent may
propose a different number within the case bounds. The Natural64 file uses
the shared objective profile recorded for the archived GPT and Qwen runs.
The transferred site is specified in the case file. The release examples
enable strict AF3 output checks.

```sh
python -m agent.orchestrator --run-config examples/paper/hard107-deepseek.json \
  --case /path/to/case.json --runs-dir runs/hard107-deepseek --gpu 0
```

For the separate 80-structure vanilla comparator:

```sh
python -m af3_epitope.runner --vanilla --case /path/to/case.json \
  --output_dir runs/vanilla80 --gpu 0 --seeds 1,2 --samples 40
```

For fixed guidance, use the [Table S3 runner](../../README.md#fixed-guidance).
