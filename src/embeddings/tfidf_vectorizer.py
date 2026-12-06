
from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectorizer():
    """
    Create a TF-IDF vectorizer adapted to Tunisian Arabizi.
    """

    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=1
    )

    return vectorizer


def fit_vectorizer(vectorizer, train_texts):
    """
    Learn the vocabulary and calculate TF-IDF
    using training texts only.
    """

    return vectorizer.fit_transform(train_texts)


def transform_texts(vectorizer, texts):
    """
    Transform new texts using the fitted vectorizer.
    """

    return vectorizer.transform(texts)
