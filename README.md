# Netflix Content Analysis: EDA, Machine Learning & Computer Vision

An end-to-end exploration of the Netflix catalog that goes from classic EDA to
text-based machine learning to computer vision on movie/show posters — three
different lenses on the same question: *what separates a Movie from a TV Show
in Netflix's catalog, and what else can we learn along the way?*

## Overview

The [Netflix Movies and TV Shows dataset](https://www.kaggle.com/datasets/shivamb/netflix-shows)
(via Kaggle) is used to:

1. **Explore** the catalog's composition — content type, ratings, genres, countries, cast, and directors.
2. **Classify & cluster** titles using NLP — a supervised model predicts Movie vs. TV Show from text alone, and unsupervised clustering surfaces thematic groupings without ever seeing the label.
3. **Classify from images** — posters are fetched from TMDB and used to predict content type from visual features only, comparing a classic color-histogram approach against pretrained CNN (MobileNetV2) embeddings.

## Contents

1. Setup
2. Loading the data
3. Data cleaning
4. Exploratory analysis
5. Word clouds (genres, countries, cast, directors)
6. Machine learning — text classification & clustering
   - TF-IDF vectorization
   - Logistic Regression: Movie vs. TV Show
   - KMeans + PCA: unsupervised thematic clustering
7. Computer vision — poster classification
   - Color histogram features + Random Forest
   - MobileNetV2 (transfer learning) embeddings + Logistic Regression
8. Summary of findings

## Key results

| Approach | Feature | Model | Accuracy |
|---|---|---|---|
| Text | TF-IDF (description + genres) | Logistic Regression | See notebook |
| Vision | Color histogram | Random Forest | 60.0% |
| Vision | MobileNetV2 embeddings | Logistic Regression | 73.3% |

**Takeaways:**
- Genre vocabulary in `listed_in` is a stronger signal than plot descriptions for telling movies and TV shows apart from text alone.
- Unsupervised clustering organizes the catalog by **genre** (documentaries, international drama, comedy, etc.), not by format — genre appears to be the dominant structural axis in the data, more than the movie/TV-show split.
- On posters, CNN embeddings clearly beat raw color histograms, consistent with the idea that layout/composition (title cards, cast grids) carries more signal than color alone. Both poster models struggle on the minority class (TV Shows) in this small sample, which points to class imbalance rather than a real visual limitation — a larger, balanced sample would be needed to confirm this.

## Tech stack

- **Data:** pandas, numpy, [`kagglehub`](https://github.com/Kaggle/kagglehub)
- **Visualization:** matplotlib, seaborn, wordcloud
- **Classic ML:** scikit-learn (TF-IDF, Logistic Regression, Random Forest, KMeans, PCA)
- **Deep learning:** TensorFlow/Keras (MobileNetV2, pretrained on ImageNet)
- **Images:** TMDB API, Pillow, requests

## Running it

```bash
pip install numpy pandas matplotlib seaborn wordcloud scikit-learn tensorflow kagglehub requests pillow
```

You'll also need:
- A [Kaggle](https://www.kaggle.com/) account/API token configured for `kagglehub` to pull the dataset.
- A free [TMDB API key](https://www.themoviedb.org/settings/api) for the poster-fetching section (Section 7). Set it as an environment variable rather than hardcoding it:

```python
import os
TMDB_API_KEY = os.environ["TMDB_API_KEY"]
```

If no valid key is provided, the poster-fetching step falls back to synthetic placeholder images so the pipeline still runs end to end.

## Notes on the dataset

- Rows missing `description`, `listed_in`, `type`, `rating`, or `title` are dropped, since these fields drive the ML/CV sections.
- The catalog is imbalanced (more movies than TV shows, and mature ratings dominate) — this is called out explicitly where it affects model interpretation.

## License

Dataset courtesy of [Shivam Bansal on Kaggle](https://www.kaggle.com/datasets/shivamb/netflix-shows). Poster images courtesy of [TMDB](https://www.themoviedb.org/). This project is for educational/portfolio purposes.
