BASE_DIR = 'flickr_data/'  
WORKING_DIR = 'working/'
IMAGE_DIR = BASE_DIR + 'Images/'
CAPTIONS_FILE = BASE_DIR + 'captions/captions.txt'  

# Model parameters
VOCAB_SIZE = 10000
MAX_LENGTH = 35
EMBEDDING_DIM = 256
LSTM_UNITS = 256
DENSE_UNITS = 256
DROPOUT_RATE = 0.5

# Training parameters
BATCH_SIZE = 32
EPOCHS = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42
VALIDATION_SPLIT = 0.1

# Feature extraction
IMAGE_SIZE = (224, 224)

# Pre-trained model
PRETRAINED_MODEL = 'vgg16'