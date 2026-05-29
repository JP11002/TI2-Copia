import pandas as pd
import re
from sklearn.model_selection import train_test_split

STOPWORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
    'he','him','his','she','her','hers','it','its','they','them','their',
    'what','which','who','whom','this','that','these','those','am','is','are',
    'was','were','be','been','being','have','has','had','having','do','does',
    'did','doing','a','an','the','and','but','if','or','because','as','until',
    'while','of','at','by','for','with','about','between','into','through',
    'during','before','after','above','below','to','from','up','down','in',
    'out','on','off','over','under','again','further','then','once','here',
    'there','when','where','why','how','all','both','each','few','more','most',
    'other','some','such','nor','only','own','same','so','than',
    'too','s','t','can','will','just','don','should','now','d','ll',
    'm','ve','re','rt'
}

def load_data(path):
    return pd.read_csv(path)


def preprocess(text: str):
    text = str(text).lower()
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)

    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def clean_dataframe(df):

    df = df.copy()

    df['airline_sentiment'] = (
        df['airline_sentiment']
        .str.strip()
        .str.lower()
    )

    df = df[
        df['airline_sentiment'].isin(['positive', 'negative'])
    ].copy()

    pos = df[df['airline_sentiment'] == 'positive'].sample(500, random_state=42)
    neg = df[df['airline_sentiment'] == 'negative'].sample(500, random_state=42)

    df = pd.concat([pos, neg]) \
        .sample(frac=1, random_state=42) \
        .reset_index(drop=True)

    # ======================================
    # Preprocess each column separately
    # ======================================

    text_cols = [
        'text',
        'airline',
    ]

    for col in text_cols:
        df[col] = df[col].fillna('')
        df[f'{col}_tokens'] = df[col].apply(preprocess)
        df[f'{col}_clean'] = df[f'{col}_tokens'].apply(lambda x: ' '.join(x))
        df[f'{col}_token_count'] = df[f'{col}_tokens'].apply(len)

    df['clean_text'] = (
    df['text_clean'] + ' ' +
    df['airline_clean']
)

    return df


def build_splits(df):
    X = df['clean_text']
    y = df['airline_sentiment'].map({'positive': 1, 'negative': 0})

    if y.isna().sum() > 0:
        raise ValueError("Hay NaN en y (revisa labels)")

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )