# Dataset Setup

We use the **Jigsaw Toxic Comment Classification** dataset (Kaggle) because its columns map
almost 1:1 to our target labels and the file is small (~64 MB).

---

## Option A — Jigsaw (recommended)

### 1. Install the Kaggle CLI (>= 1.8)
```powershell
pip install --upgrade kaggle
```

### 2. Authenticate (new API-token system)
Kaggle's modern CLI supports two ways — either works:

**Option 2a — browser login (easiest):**
```powershell
python -m kaggle auth login
```
Sign in, click **Authorize**; credentials are cached locally.

**Option 2b — access token:**
1. Kaggle → **Settings → API Tokens → Generate New Token**, copy the `KGAT_...` token.
2. Save it to `~/.kaggle/access_token` (PowerShell):
```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
$tok = Read-Host "Paste your KGAT_ token"
[IO.File]::WriteAllText("$env:USERPROFILE\.kaggle\access_token", $tok.Trim())
```

> **Legacy alternative:** the old `kaggle.json` (username + key) still works if you place it at
> `~/.kaggle/kaggle.json`. The new token file above is preferred.

### 3. Accept the competition rules (one-time, in browser)
Open https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/rules
and click **"I Understand and Accept"**. Downloads return 403 until you do.

### 4. Download into `data/raw/`
```powershell
python -m kaggle competitions download -c jigsaw-toxic-comment-classification-challenge -p data/raw
```

### 5. Unzip (note: the outer zip contains inner `.csv.zip` files)
```powershell
Expand-Archive -Path data/raw/jigsaw-toxic-comment-classification-challenge.zip -DestinationPath data/raw -Force
Get-ChildItem data/raw -Filter *.csv.zip | ForEach-Object { Expand-Archive -Path $_.FullName -DestinationPath data/raw -Force }
```

You should end up with:

```
data/raw/
├── train.csv          # <-- the file we train/evaluate on
├── test.csv
├── test_labels.csv
└── sample_submission.csv
```

### Expected schema of `train.csv`
| column | meaning |
|---|---|
| `id` | comment id |
| `comment_text` | the comment |
| `toxic` | 1 if toxic |
| `severe_toxic` | 1 if severely toxic |
| `obscene` | 1 if obscene |
| `threat` | 1 if threatening |
| `insult` | 1 if insulting |
| `identity_hate` | 1 if attacks an identity group |

We use `comment_text` + the label columns and derive a **single label** by priority
(`threat > severe_toxic > identity_attack > insult > toxic > safe`).

---

## Option B — Civil Comments (alternative / fairness)

Bigger (~1.8M comments) with identity-group breakdowns — great for fairness analysis.
Use Hugging Face `datasets` (no TensorFlow needed):

```powershell
pip install datasets
```
```python
from datasets import load_dataset
ds = load_dataset("google/civil_comments", split="train")
# columns: text, toxicity, severe_toxicity, obscene, threat, insult, identity_attack, ...
```

> Not recommended via TensorFlow Datasets on this machine: TensorFlow is incompatible with NumPy 2.x
> here (`_ARRAY_API not found`). The Hugging Face route avoids TensorFlow entirely.

---

## Offline fallback

If the dataset isn't available yet, you can still run the code by pointing `load_train()` at a CSV
with the same columns. The ETL/EDA/ML/pipeline code is dataset-agnostic to the schema above.
