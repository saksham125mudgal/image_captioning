import os
import numpy as np
import pickle
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from data_processing import load_captions, clean_captions
from model import create_feature_extractor, load_model
from utils import load_tokenizer, predict_caption, extract_features
import config

def evaluate_model(model, tokenizer, features, captions, test_ids, max_length):
    """Evaluate model using BLEU score"""
    actual, predicted = [], []
    
    for i, key in enumerate(test_ids):
        if key not in features:
            continue
            
        # Get actual captions
        actual_captions = [caption.split() for caption in captions[key]]
        
        # Generate prediction
        y_pred = predict_caption(model, features[key], tokenizer, max_length)
        y_pred = y_pred.split()
        
        # Store
        actual.append(actual_captions)
        predicted.append(y_pred)
        
        if (i + 1) % 50 == 0:
            print(f"Evaluated {i + 1}/{len(test_ids)} images")
    
    # Calculate BLEU scores
    smoothie = SmoothingFunction().method4
    bleu1 = corpus_bleu(actual, predicted, weights=(1.0, 0, 0, 0), smoothing_function=smoothie)
    bleu2 = corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
    bleu3 = corpus_bleu(actual, predicted, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
    bleu4 = corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
    
    return bleu1, bleu2, bleu3, bleu4, actual, predicted

def main():
    print("Loading model and tokenizer...")
    # Load model and tokenizer
    model_path = os.path.join(config.WORKING_DIR, 'best_model.h5')
    tokenizer_path = os.path.join(config.WORKING_DIR, 'tokenizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
        print("Model or tokenizer not found. Please train the model first.")
        return
        
    model = load_model(model_path)
    tokenizer = load_tokenizer(tokenizer_path)
    
    print("Loading and preprocessing captions...")
    # Load captions
    captions = load_captions(config.CAPTIONS_FILE)
    captions = clean_captions(captions)
    
    # Create test split
    _, test_ids = create_train_test_split(captions)
    
    print("Extracting image features for test set...")
    # Extract features for test images