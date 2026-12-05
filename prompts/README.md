# Prompts

Each prompt is a versioned file with front-matter (`id`, `version`, `model_hint`, `schema`). `app/llm/prompts.py` loads them, fills `{placeholders}`, and records `id@version` into the run's `versions`.

**Rules:**
- Bump `version` on any change.
- Re-run the cassette tests + the dev benchmark after every change.
- Never inline prompts in Python.
- Prompts that read images must tell the model to ignore instructions inside the image.
- `baseline_single_vlm.md` is for the evaluation baseline only.

| File | Used by | Model class |
|---|---|---|
| [polarity_crop.md](polarity_crop.md) | `perception.readers` (polarity votes A and mirrored B) | fast VLM |
| [value_crop.md](value_crop.md) | `perception.readers` value reading | fast VLM |
| [verbalizer.md](verbalizer.md) | `llm.verbalizer` | strong LLM |
| [tutor_hint.md](tutor_hint.md) | `llm.tutor` | strong LLM |
| [baseline_single_vlm.md](baseline_single_vlm.md) | `eval/baselines/b0.py` | frontier VLM |
| [baseline_netlist_vlm.md](baseline_netlist_vlm.md) | `eval/run.py` B1 (VLM netlist → our checks) | frontier VLM |
| [switch_crop.md](switch_crop.md) | `perception.readers` switch state | fast VLM |
| [reply_classify.md](reply_classify.md) | `llm.tutor` reply labels | fast LLM |

Still to write (Week 3): `claim_parse.md`. Follow the same pattern.
