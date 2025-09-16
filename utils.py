import numpy as np
import pickle
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import config

def idx_to_word(integer, tokenizer):
    """Convert index to word using tokenizer"""
    if integer == 0:
        return None
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def predict_caption(model, image, tokenizer, max_length):
    """Generate caption for an image"""
    in_text = 'startseq'
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = model.predict([image, sequence], verbose=0)
        yhat = np.argmax(yhat)
        word = idx_to_word(yhat, tokenizer)
        if word is None:
            break
        in_text += " " + word
        if word == 'endseq':
            break
    return in_text

def save_tokenizer(tokenizer, path):
    """Save tokenizer to file"""
    with open(path, 'wb') as f:
        pickle.dump(tokenizer, f)

def load_tokenizer(path):
    """Load tokenizer from file"""
    with open(path, 'rb') as f:
        return pickle.load(f)

def extract_features(feature_extractor, image_ids):
    """Extract features for all images"""
    features = {}
    
    for i, img_id in enumerate(image_ids):
        img_path = os.path.join(config.IMAGE_DIR, img_id + '.jpg')
        
        # Try different extensions if needed
        if not os.path.exists(img_path):
            img_path = os.path.join(config.IMAGE_DIR, img_id + '.jpeg')
        if not os.path.exists(img_path):
            img_path = os.path.join(config.IMAGE_DIR, img_id + '.png')
        
        if not os.path.exists(img_path):
            print(f"Image not found: {img_id}")
            continue
            
        try:
            img = load_image(img_path)
            feature = feature_extractor.predict(img, verbose=0)
            features[img_id] = feature
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(image_ids)} images")
                
        except Exception as e:
            print(f"Error processing image {img_id}: {e}")
    
    return features

def load_image(image_path):
    """Load and preprocess image"""
    img = load_img(image_path, target_size=config.IMAGE_SIZE)
    img = img_to_array(img)
    img = img.reshape((1, img.shape[0], img.shape[1], img.shape[2]))
    # Preprocess for VGG16
    img = img.astype('float32')
    img = img / 255.0
    return img