# lyricaps
## Simple, stand-alone Python package for synthetic English songs lyrics captioning

<img width="1536" height="1024" alt="lyricaps" src="https://github.com/user-attachments/assets/3e401c5e-69fe-4a5b-8338-c381e71636b9" />

***

## Installation

```sh
!pip install -U lyricaps
```

***

## Use as follows

### Quick Start

```python
from lyricaps import LyricDescriber

d = LyricDescriber(deterministic=True, seed=42, max_workers=8, verbose=1)

# Single song (a (title, artist, lyrics) tuple):
desc = d.describe(("Paper Boats", "L. Marlowe", "...lyrics..."))
print(desc.description)     # the synthetic description
print(desc.as_dict())       # full structured record (themes, keywords...)

# Full dataset (list of tuples or dicts), threaded + tqdm progress bar:
results = d.describe(songs)                 # input order is preserved
results = d.describe(songs, workers=16)     # override worker count

# Non-deterministic wording (fresh templates/synonyms on every run):
d2 = LyricDescriber(deterministic=False)
desc = d2.describe_one("Title", "Artist", "lyrics text")	
```

## Attribution

* lyricaps was passionately vibe-coded with [Z AI](https://chat.z.ai/)
* Artwork is a courtesy of [OpenAI ChatGPt](https://chatgpt.com/)

***

### Project Los Angeles
### Tegridy Code 2026
