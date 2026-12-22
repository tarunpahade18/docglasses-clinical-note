# Clinical Note Generation with QLoRA

This project fine-tunes a small open-weight language model to turn
doctor–patient conversations into structured JSON notes. The work was
completed as a take-home assignment for DocGlasses AI.

This is an experimental research prototype and is not intended for
clinical use.

## Model and resources

- **Base model:** `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`
- **Dataset:** [MTS-Dialog](https://huggingface.co/datasets/lyumengxian/MTS-Dialog)
- **Hardware:** Google Colab Tesla T4
- **Fine-tuning:** QLoRA using Unsloth
- **LoRA adapter:** [ADD YOUR VERIFIED HUGGING FACE ADAPTER LINK]
- **Time spent:** [ADD YOUR ACTUAL TOTAL HOURS]

## Setup and reproduction

1. Open `clinicfinetuning.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the notebook cells in order.
4. The notebook downloads the dataset and base model, evaluates the
   base model, trains an adapter, evaluates the fine-tuned model,
   and exports the merged model to Q4_K_M GGUF.
5. The final inference cell starts a local llama.cpp server and sends
   it a synthetic example request.

Results and predictions are saved under `docglasses_output` in the
Colab runtime. The `results/` directory in this repository contains
the outputs from my recorded run.

Dependencies are installed in the notebook. Package versions are not
pinned, so changes in Colab or upstream packages may require adjustments.

## Data and limitations

MTS-Dialog provides a dialogue and an annotated **single note section**
for each example. I mapped supported section headers to one of the
five requested JSON fields and used an empty string for the remaining
fields.

This is a weak-label approximation: an empty field in the training
target does not necessarily mean the corresponding information is
absent from the conversation. Consequently, this training setup can
teach the model to omit information. ROUGE-L is measured only on the
annotated field, so it is not a full-note quality score.

I selected 50 examples from the dataset's test split. Exact duplicate
test conversations were excluded from training. The selected test set
contains 42 history, 4 chief complaint, 2 assessment and 2 medication
examples; it contains no plan examples. Performance on plan generation
therefore cannot be assessed from this test set.

## Training configuration

| Setting | Value |
| --- | --- |
| Training examples retained | 599 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Learning rate | 2e-4 |
| Epochs | 1 |
| Maximum sequence length | 2048 |
| Training time | 99.9 seconds |
| Peak reserved GPU memory | 7.32 GiB |
| GPU | Tesla T4 |

The notebook specified a batch size of 2 and gradient accumulation of
4. In the recorded run, Unsloth enabled packing and reported an
effective batch size and gradient accumulation of 1 for packed rows.

## Evaluation

Both models were evaluated on the same 50 held-out examples.

| Model | Strict valid JSON with all five fields | Mean ROUGE-L on annotated field |
| --- | ---: | ---: |
| Base model | 0/50 (0%) | 0.000 |
| Fine-tuned model | 50/50 (100%) | 0.210 |

**Interpretation:** JSON validity uses strict `json.loads()` on the
entire output. The base model produced Markdown-fenced JSON in at least
some cases, which the parser counts as invalid. Invalid outputs receive
a ROUGE-L score of zero. Therefore, the table is useful for comparing
the exact output-format requirement, but it does not establish that
the base model had zero content overlap or that fine-tuning improved
clinical factual accuracy.

Predictions are available in `results/base_predictions.json` and
`results/finetuned_predictions.json`.

## Error analysis

The following examples are from the saved fine-tuned predictions.
Each generated claim was compared with its source conversation.

| Test ID | Generated claim | Issue |
| --- | --- | --- |
| 95 | “bilateral buttock pain” | The dialogue describes pain on the right side, not both sides. |
| 53 | “72-year-old male” | The dialogue addresses the patient as sir but does not state an age. |
| 197 | “laparoscopic cholecystectomy” | The conversation mentions a procedure but does not identify its type. |
| 149 | “56-year-old male” | The conversation does not state the patient's age. |
| 18 | “denies any significant medical problems” | The doctor explicitly mentions hypertension, high cholesterol and osteoarthritis. |

The model also omitted information. In the synthetic serving example,
it omitted that the headache began yesterday and left the chief
complaint and medication fields empty. Valid JSON therefore does not
guarantee a complete or faithful note.

## GGUF serving example

The fine-tuned adapter was merged and exported to Q4_K_M GGUF using
Unsloth, then served locally using llama.cpp.

**Conversation:**

> Doctor: What brings you in? Patient: I have had a mild headache
> since yesterday. I have not taken any medicine.

**Model response:**

```json
{
  "chief_complaint": "",
  "history": "Mild headache.",
  "medications": "",
  "assessment": "",
  "plan": ""
}
```

The full request and response are in `results/server_example.json`.

## What I would improve with a week and a larger GPU

I would use a dataset with complete notes or build carefully reviewed
five-field targets instead of treating unannotated fields as empty.
I would use a larger, balanced test set that includes plan examples
and measure factual errors and omissions separately from JSON validity
and text overlap. I would compare strict JSON parsing with a clearly
reported Markdown-fence normalization step, then evaluate the models
on equal terms. Finally, I would test a larger model and measure its
latency, memory use and output quality after quantization.

## Tools used

- Google Colab and NVIDIA T4
- Unsloth, Hugging Face datasets and TRL
- llama.cpp for GGUF inference
- ChatGPT as a coding assistant for notebook generation,
  debugging and documentation
- Public documentation for the libraries above
