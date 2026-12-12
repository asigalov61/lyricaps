import nltk


def download_nltk_data():
    packages = (
        "stopwords",
        "wordnet",
        "omw-1.4",
    )

    for package in packages:
        try:
            nltk.download(package, quiet=True, raise_on_error=True)
        except Exception as e:
            print(f"Warning: Could not download NLTK resource '{package}': {e}")


def check_nltk_data():
    resources = (
        "corpora/stopwords",
        "corpora/wordnet",
        "corpora/omw-1.4",
    )

    for resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError:
            return False

    return True