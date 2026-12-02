# Hugging Face LLM Training and Inference Pipelines

A collection of learning notebooks that show, task by task, how to run inference and fine-tune models with the Hugging Face ecosystem (`transformers`, `datasets`, `evaluate`): question answering, text generation, sentiment classification, named entity recognition, sequence-to-sequence, speech and image classification. Each notebook generally follows the same pattern: quick `pipeline()` inference, manual inference with tokenizer and model, `Trainer` fine-tuning, save, push to the Hub and reload.

## Repository layout

```
All-Collab-LLM's/            Notebooks run on Google Colab (NLP tasks) + notebook_dir.py
All-Jupyter-LLM's/           Notebooks run locally with an NVIDIA GPU (audio and vision)
LLM Environment Setup/       setup_env.ps1 - Windows script that builds a Python 3.10 + CUDA 11.8 environment
LICENSE                      MIT
```

## Notebooks

### Colab notebooks (`All-Collab-LLM's/`)

| Notebook | Task and model | What it does |
|---|---|---|
| `AutoModelForQuestionAnswering.ipynb` | Extractive QA, `distilbert-base-uncased` on SQuAD | Pipeline and manual start/end-logit decoding with `distilbert-base-uncased-distilled-squad`, then fine-tunes DistilBERT on a 2,000-example SQuAD subset (500 for validation) with custom label alignment, saves and pushes it. |
| `CausalLLM_All.ipynb` | Text generation, `gpt2` on WikiText-2 | Sampling with `pipeline` and `generate()` (temperature, `max_length`), then fine-tunes GPT-2 for 1 epoch (18,359 steps) with `DataCollatorForLanguageModeling`, saves and pushes it. |
| `Classification_Sentiment_Analysis_Custom_Infer_Pipeline_HuggingFace_all_in_one.ipynb` | Sentiment, `distilbert-base-uncased` on IMDb | Fine-tunes on a 2,000-review train / 1,000-review test subset for 3 epochs (accuracy, precision, recall, F1 metrics), runs manual softmax inference and a `pipeline`, pushes to the Hub. |
| `NERLLM_train_infer_pipeline.ipynb` | Named entity recognition, `bert-base-uncased` on CoNLL-2003 | Aligns word labels to sub-word tokens, trains 3 epochs with `seqeval` metrics, evaluates on the test split, pushes to the Hub and runs the `ner` pipeline with and without aggregation. |
| `PipeLine_NLP_All.ipynb` | Many tasks via `pipeline()` | Text classification, token classification, fill-mask, text generation, summarization (`facebook/bart-large-cnn`), English to French translation, QA, image classification (ViT), image segmentation (SegFormer) and image captioning. |
| `Seq2SeqLM.ipynb` | Seq2seq, `t5-small` | Pipeline and manual `generate()` for translation, then a toy `Seq2SeqTrainer` run on a 2-example dataset to show the training flow, pushed to the Hub. |
| `notebook_dir.py` | Utility | Removes the `widgets` metadata block from all notebooks in a folder (a common cause of GitHub failing to render Colab notebooks). The folder path is hard-coded at the top of the file, so edit it first. |

### Local notebooks (`All-Jupyter-LLM's/`)

| Notebook | What it does |
|---|---|
| `ViT_Classification/LLm_VIT_Trainer_all.ipynb` | `google/vit-base-patch16-224` image classification: pipeline and manual inference on GPU, then fine-tuning on a tiny CIFAR-10 subset (200 train, 50 test, 2 epochs), save and push to the Hub. |
| `ViT_Classification/TestNotebook.ipynb` | GPU sanity check (CUDA available, matrix multiplication on the GPU). |
| `Audio_Wav2Vec2/Custum_Wav2vec2_Pipeline_Inf_Trainer.ipynb` | Wav2Vec2 (`facebook/wav2vec2-base-960h`) speech recognition on a 1% slice of Common Voice, plus a draft `Trainer` setup. **Unfinished:** `wer_metric` is never defined and the cells have no saved output. |
| `Audio_Wav2Vec2/Notebook.ipynb` | Environment check that prints Python, PyTorch, CUDA and library versions. |
| `Audio_Wav2Vec2/threecircles.wav` | Sample audio file (about 8.8 MB). |

## Tech stack

Python 3.10, PyTorch, Hugging Face `transformers`, `datasets`, `evaluate`, `accelerate`, `seqeval`, scikit-learn, Pillow, matplotlib, Jupyter, PowerShell (setup script).

## How to run

**On Colab (NLP notebooks):** upload a notebook from `All-Collab-LLM's/` to [Google Colab](https://colab.research.google.com/) (File, Open notebook, GitHub tab works too), pick a GPU runtime for the training notebooks and run the cells in order. Each notebook installs what it needs, for example `pip install datasets evaluate seqeval`.

**Locally on Windows (audio and vision notebooks):**

1. Run `LLM Environment Setup/setup_env.ps1` in PowerShell. It asks for a project folder name and an environment name, creates a venv with `py -3.10`, installs `jupyter ipykernel transformers datasets evaluate accelerate` and the CUDA 11.8 builds of `torch torchvision torchaudio`, and registers a Jupyter kernel. The base folder is hard-coded to `C:\Users\Talha Shaikh\Downloads\LLm\All-Jupyter-LLM's`, so edit `$basePath` in the script for your machine.
2. Start Jupyter, select the new kernel and open a notebook.

To do it by hand instead:

```bash
pip install jupyter transformers datasets evaluate accelerate seqeval scikit-learn
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**Hugging Face login:** the notebooks end with `notebook_login()` and `push_to_hub(...)` using repo names under the author's account (`Noobhacker69/...`). You need your own Hugging Face token with write access and should change `repo_name` to your own namespace. Downloading public models and datasets works without a token.

## Results shown in the saved outputs

These are single runs on small subsets, quoted from the notebook outputs:

- **NER (CoNLL-2003 test split):** F1 0.897, precision 0.886, recall 0.908, token accuracy 0.979 after 3 epochs.
- **Sentiment (IMDb subset):** the fine-tuned model labels "this is a bad movie" as NEGATIVE (probability 0.972) and "I love the movie" as POSITIVE (0.969). The notebook does not print an overall test accuracy.
- **GPT-2 on WikiText-2:** final training loss about 3.157 after 1 epoch (about 80 minutes on Colab, per the saved run time).
- **ViT on CIFAR-10 subset:** training loss about 1.365 after 50 steps. No accuracy figure is printed.
- **Seq2seq:** the toy 2-example run ends with an eval loss of 0.187. The saved outputs show `t5-small` answering the "translate English to Italian" prompts with German, because t5-small was only trained for English to German, French and Romanian translation.

## Notes and limitations

- These are tutorials and experiments, not benchmarks. Datasets are subsampled, runs are short, and some generated text is low quality.
- Package versions are not pinned and there is no `requirements.txt`. The Colab runs used Python 3.12 and the local runs Python 3.10.7 with PyTorch 2.7.1+cu118 on an NVIDIA RTX 3060 Laptop GPU.
- `All-Jupyter-LLM's/Audio_Wav2Vec2/Custum_Wav2vec2_Pipeline_Inf_Trainer.ipynb` is a draft and will not run end to end as written.

## License

MIT, see [LICENSE](LICENSE).

## Author

Talha Shaikh ([noobhacker02](https://github.com/noobhacker02)). Contact: talhatalha1971@gmail.com
