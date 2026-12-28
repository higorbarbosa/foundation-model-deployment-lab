"""Tiny supervised text classifier. Only synthetic strings are used."""
import os, json
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

def model_fn(model_dir):
    with open(os.path.join(model_dir, 'examples.json')) as f:
        rows=json.load(f)
    return make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=0.25)).fit(
        [r[0] for r in rows],[r[1] for r in rows])

def input_fn(body, content_type):
    return [json.loads(body)['text']]

def predict_fn(inputs, model):
    return {'category':str(model.predict(inputs)[0])}

def output_fn(prediction, accept):
    return json.dumps(prediction)
