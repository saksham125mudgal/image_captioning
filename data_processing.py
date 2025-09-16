import numpy as np
import pandas as pd
import os
import re
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical, Sequence
import config

def load_captions(filename):
    """Load image captions from file with better error handling"""
    # Normalize the path (remove any trailing slashes that might cause issues)
    filename = filename.rstrip('/\\')
    
    print(f"Attempting to load captions from: {os.path.abspath(filename)}")
    
    # Check if file exists
    if not os.path.exists(filename):
        print(f"Error: File does not exist at path: {filename}")
        print(f"Current working directory: {os.getcwd()}")
        print("Files in current directory:")
        for item in os.listdir('.'):
            print(f"  - {item}")
        return {}
    
    # Check if it's actually a file (not a directory)
    if not os.path.isfile(filename):
        print(f"Error: {filename} is a directory, not a file")
        return {}
    
    # Check if we have read permissions
    if not os.access(filename, os.R_OK):
        print(f"Error: No read permissions for file: {filename}")
        print("Please check file permissions or run as administrator")
        return {}
    
    mapping = {}
    line_count = 0
    error_count = 0
    
    try:
        # Try different encodings in case of encoding issues
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(filename, 'r', encoding=encoding) as file:
                    print(f"Successfully opened file with encoding: {encoding}")
                    
                    for line in file:
                        line_count += 1
                        line = line.strip()
                        if not line:
                            continue
                        
                        # Handle comma-separated format: image.jpg,caption text
                        if ',' in line:
                            parts = line.split(',', 1)
                        # Handle tab-separated format: image.jpg\tcaption text  
                        elif '\t' in line:
                            parts = line.split('\t', 1)
                        # Handle space-separated format: image.jpg caption text
                        else:
                            parts = line.split(' ', 1)
                        
                        if len(parts) < 2:
                            error_count += 1
                            if line_count <= 5:  # Only show first few errors
                                print(f"Warning: Line {line_count} has invalid format: {line}")
                            continue
                        
                        image_name, caption = parts
                        image_name = image_name.strip()
                        caption = caption.strip()
                        
                        # Remove file extension from image name
                        image_id = os.path.splitext(image_name)[0]
                        
                        # Add to mapping
                        if image_id not in mapping:
                            mapping[image_id] = []
                        mapping[image_id].append(caption)
                    
                    print(f"Successfully loaded captions for {len(mapping)} images")
                    print(f"Processed {line_count} lines, {error_count} errors")
                    
                    # Show sample data
                    if mapping:
                        sample_keys = list(mapping.keys())[:3]
                        print("\nSample data:")
                        for key in sample_keys:
                            print(f"  {key}: {mapping[key][0]}")
                    
                    return mapping
                    
            except UnicodeDecodeError:
                print(f"Failed with encoding {encoding}, trying next...")
                continue
                
        print("Failed to read file with any encoding")
        return {}
        
    except PermissionError:
        print(f"Permission denied when trying to read: {filename}")
        return {}
    except Exception as e:
        print(f"Error loading captions from {filename}: {e}")
        return {}

def clean_captions(mapping):
    """Clean and preprocess captions"""
    for key, captions in mapping.items():
        for i in range(len(captions)):
            caption = captions[i]
            # Convert to lowercase
            caption = caption.lower()
            # Remove special characters but keep basic punctuation
            caption = re.sub(r'[^a-zA-Z0-9\s]', '', caption)
            # Remove multiple spaces
            caption = re.sub(r'\s+', ' ', caption).strip()
            # Add start and end sequence tokens
            caption = 'startseq ' + caption + ' endseq'
            captions[i] = caption
    return mapping

def get_all_captions(mapping):
    """Get all captions as a list"""
    all_captions = []
    for key in mapping:
        for caption in mapping[key]:
            all_captions.append(caption)
    return all_captions

def create_tokenizer(captions):
    """Create and fit tokenizer on captions"""
    tokenizer = Tokenizer(
        num_words=config.VOCAB_SIZE, 
        oov_token="<OOV>",
        filters='!"#$%&()*+.,-/:;=?@[\\]^_`{|}~ '
    )
    tokenizer.fit_on_texts(captions)
    return tokenizer

def get_max_length(captions):
    """Get maximum length of captions"""
    return max(len(caption.split()) for caption in captions)

def load_image(image_path):
    """Load and preprocess image"""
    img = load_img(image_path, target_size=config.IMAGE_SIZE)
    img = img_to_array(img)
    img = img.reshape((1, img.shape[0], img.shape[1], img.shape[2]))
    # Preprocess for VGG16
    img = img.astype('float32')
    img = img / 255.0
    return img

def create_train_test_split(mapping):
    """Create train-test split"""
    image_ids = list(mapping.keys())
    train, test = train_test_split(
        image_ids, 
        test_size=config.TEST_SIZE, 
        random_state=config.RANDOM_STATE
    )
    return train, test

def data_generator(data_keys, mapping, features, tokenizer, max_length, vocab_size, batch_size):
    """Simple generator function that yields batches"""
    while True:
        # Shuffle keys each epoch
        shuffled_keys = data_keys.copy()
        np.random.shuffle(shuffled_keys)
        
        X1_batch, X2_batch, y_batch = [], [], []
        
        for key in shuffled_keys:
            if key not in features:
                continue
                
            captions = mapping[key]
            caption = np.random.choice(captions)
            seq = tokenizer.texts_to_sequences([caption])[0]
            
            # Use only one sequence per image to keep it simple
            if len(seq) > 1:
                i = min(3, len(seq) - 1)  # Use a fixed position
                in_seq, out_seq = seq[:i], seq[i]
                in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                
                X1_batch.append(features[key][0])
                X2_batch.append(in_seq)
                y_batch.append(out_seq)
            
            # Yield when we have a full batch
            if len(X1_batch) >= batch_size:
                yield [np.array(X1_batch[:batch_size]), np.array(X2_batch[:batch_size])], np.array(y_batch[:batch_size])
                X1_batch, X2_batch, y_batch = X1_batch[batch_size:], X2_batch[batch_size:], y_batch[batch_size:]
        
        # Yield any remaining samples
        if len(X1_batch) > 0:
            yield [np.array(X1_batch), np.array(X2_batch)], np.array(y_batch)