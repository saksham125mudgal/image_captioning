import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, Add, BatchNormalization
import config

def create_feature_extractor():
    """Create VGG16 feature extractor"""
    base_model = VGG16(weights='imagenet', include_top=True)
    model = Model(inputs=base_model.inputs, outputs=base_model.layers[-2].output)
    return model

def define_model(vocab_size, max_length):
    """Define the CNN-LSTM model architecture"""
    # Feature extractor model (CNN)
    inputs1 = Input(shape=(4096,))
    fe1 = Dropout(config.DROPOUT_RATE)(inputs1)
    fe2 = Dense(config.DENSE_UNITS, activation='relu')(fe1)
    fe3 = BatchNormalization()(fe2)
    
    # Sequence model (LSTM)
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, config.EMBEDDING_DIM, mask_zero=True)(inputs2)
    se2 = Dropout(config.DROPOUT_RATE)(se1)
    se3 = LSTM(config.LSTM_UNITS, return_sequences=False)(se2)
    se4 = BatchNormalization()(se3)
    
    # Decoder model
    decoder1 = Add()([fe3, se4])
    decoder2 = Dense(config.DENSE_UNITS, activation='relu')(decoder1)
    decoder3 = Dropout(config.DROPOUT_RATE)(decoder2)
    decoder4 = BatchNormalization()(decoder3)
    outputs = Dense(vocab_size, activation='softmax')(decoder4)
    
    # Tie it together
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(
        loss='categorical_crossentropy', 
        optimizer='adam',
        metrics=['accuracy']
    )
    
    return model

def load_model(model_path):
    """Load a saved model"""
    return tf.keras.models.load_model(model_path)