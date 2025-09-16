import os
import pickle
import time
from data_processing import load_captions, clean_captions, get_all_captions, create_tokenizer
from data_processing import get_max_length, create_train_test_split,data_generator
from model import create_feature_extractor, define_model
from utils import extract_features, save_tokenizer
import config

def main():
    print("Loading and preprocessing captions...")
    # Load and preprocess captions
    captions = load_captions(config.CAPTIONS_FILE)
    if not captions:
        print("Error: No captions loaded. Please check your captions file path and format.")
        return
    
    print(f"Loaded captions for {len(captions)} images")
    captions = clean_captions(captions)
    
    # Create tokenizer
    all_captions = get_all_captions(captions)
    tokenizer = create_tokenizer(all_captions)
    vocab_size = len(tokenizer.word_index) + 1
    max_length = get_max_length(all_captions)
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Max caption length: {max_length}")
    
    # Create train-test split
    train_ids, test_ids = create_train_test_split(captions)
    
    print(f"Training on {len(train_ids)} images, testing on {len(test_ids)} images")
    
    print("Extracting image features...")
    # Extract image features for training set only to save memory
    feature_extractor = create_feature_extractor()
    features = extract_features(feature_extractor, train_ids)
    
    print(f"Extracted features for {len(features)} training images")
    
    print("Creating model...")
    # Create model
    model = define_model(vocab_size, max_length)
    model.summary()
    
    print("Training model...")
    # Train model
    steps = len(train_ids) // config.BATCH_SIZE
    if steps == 0:
        steps = 1
    
    # Create data generator
    generator = data_generator(
    train_ids, captions, features, tokenizer, 
    max_length, vocab_size, config.BATCH_SIZE
)
    
    # Train the model
    history = model.fit(
        generator,
        epochs=config.EPOCHS,
        steps_per_epoch=steps,
        verbose=1
    )
    
    # Save model and tokenizer
    print("Saving model and tokenizer...")
    os.makedirs(config.WORKING_DIR, exist_ok=True)
    model.save(os.path.join(config.WORKING_DIR, 'best_model.h5'))
    save_tokenizer(tokenizer, os.path.join(config.WORKING_DIR, 'tokenizer.pkl'))
    
    # Save training history
    with open(os.path.join(config.WORKING_DIR, 'training_history.pkl'), 'wb') as f:
        pickle.dump(history.history, f)
    
    print("Training completed!")

if __name__ == "__main__":
    main()