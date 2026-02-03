import string
import time
from PIL import Image
import numpy as np 
import pandas as pd
from pickle import dump, load
import os
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.applications.xception import Xception, preprocess_input # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array # type: ignore
from tensorflow.keras.preprocessing import text # type: ignore
from tensorflow.keras.preprocessing.text import Tokenizer # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
from tensorflow.keras.models import Model, load_model # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
from tensorflow.keras.layers import add # type: ignore
from tensorflow.keras.layers import Input, Dense, Dropout, Embedding, LSTM # type: ignore
from tqdm import tqdm

def load_doc(filename):
    file = open(filename, 'r')
    text = file.read()
    file.close()
    return text
def all_img_captions(filename):
    file = load_doc(filename)
    captions = file.split('\n')
    descriptions = {}
    for caption in captions[:-1]:
        img, caption = caption.split('\t')
        if img[:-2] not in descriptions:
            descriptions[img[:-2]] = []
        else:
            descriptions[img[:-2]].append(caption)

    return descriptions

def clean_text(captions):
    table = str.maketrans('', '', string.punctuation)
    for img, caps in captions.items():
        for i, img_caption in enumerate(caps):
            img_caption = img_caption.replace('-', ' ')
            desc = img_caption.split()
            desc = [word.lower() for word in desc]
            desc = [w.translate(table) for w in desc]
            desc = [word for word in desc if len(word)>1]
            desc = [word for word in desc if word.isalpha()]
        
            img_caption = ' '.join(desc)
            captions[img][i] = img_caption
    return captions

def text_vocabulary(descscriptions):
    vocab = set()
    for key in descscriptions.keys():
        [vocab.update(d.split()) for d in descscriptions[key]]
    return vocab

def save_descriptions(descriptions, filename):
    lines = list()
    for key, desc_list in descriptions.items():
        for desc in desc_list:
            lines.append(key + '\t' + desc)
    data = '\n'.join(lines)
    file=open(filename, 'w')
    file.write(data)
    file.close()

dataset_text = "Flicker8k_text"
dataset_images = "Flicker8k_Dataset"
filename = dataset_text + '/' + 'Flickr8k.token.txt'
descriptions= all_img_captions(filename)
print('Loaded: %d ' % len(descriptions))

clean_descriptions = clean_text(descriptions)
vocabulary = text_vocabulary(clean_descriptions)
print('Vocabulary Size: %d' % len(vocabulary))
save_descriptions(clean_descriptions, 'descriptions.txt')

def get_file(filename, url):
    import urllib.request
    urllib.request.urlretrieve(url, filename)
    return filename

def download_with_retry(url, filename, max_retries=3):
    for attempt in range(max_retries):
        try:
            return get_file(filename, url)
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            print("Download attempt failed")
            time.sleep(2)

# Use built-in imagenet weights instead of manual download
xception_model = Xception(include_top=False, pooling='avg', weights='imagenet')

def extract_features(directory):
    features = {}
    valid_images = ['.jpg', '.jpeg', '.png']
    for img in tqdm(os.listdir(directory)):
        ext = os.path.splitext(img)[1]
        if ext.lower() not in valid_images:
            continue
        filename = directory + '/' + img
        # load, convert and preprocess image for Xception
        img_obj = load_img(filename, target_size=(299, 299))
        image = img_to_array(img_obj)
        image = np.expand_dims(image, axis=0)
        image = preprocess_input(image)

        feature = xception_model.predict(image)
        # squeeze batch dimension
        features[img] = feature[0]
    return features

features = extract_features(dataset_images)
dump(features, open('features.p', 'wb'))

def loadphotos(filename):
    feature = load(open('features.p', 'rb'))
    file = load_doc(filename)
    photos = file.split('\n')[:-1]
    photos_present= [photo for photo in photos if os.path.exists(os.path.join(dataset_images, photo))]

    return photos_present, feature


def load_clean_descriptions(filename, photos):
    file = load_doc(filename)
    descriptions = {}
    for line in file.split('\n'):
        words = line.split()
        if len(words) < 1:
            continue
        img, img_caption = words[0], words[1:]
        if img in photos:
            if img not in descriptions:
                descriptions[img] = []
            desc = '<start> ' + ' '.join(img_caption) + ' <end>'
            descriptions[img].append(desc)
    return descriptions
  
def load_features(photos):
    all_features = load(open('features.p', 'rb'))
    features = {k: all_features[k] for k in photos}
    return features


 
filename = dataset_text + '/' + 'Flickr_8k.trainImages.txt'
train_images, _ = loadphotos(filename)
train_description = load_clean_descriptions('descriptions.txt', loadphotos(filename)[0])

train_features = load_features(train_images)

def dict_to_list(descriptions):
    all_desc = []
    for key in descriptions.keys():
        [all_desc.append(d) for d in descriptions[key]]
    return all_desc


def create_tokenizer(descriptions):
    desc_list = dict_to_list(descriptions)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(desc_list)
    return tokenizer

tokenizer = create_tokenizer(train_description)
dump(tokenizer, open('tokenizer.p', 'wb'))


vocab_size = len(tokenizer.word_index) + 1
print(vocab_size)


def max_length_descriptions(descriptions):
    desc_list = dict_to_list(descriptions)
    return max(len(d.split()) for d in desc_list)

max_length = max_length_descriptions(train_description)
print(max_length)

def data_generator(descriptions, features, tokenizer, max_length, vocab_size):
    def generator():
        while True:
            for key, desc_list in descriptions.items():
                # feature stored as array of shape (2048,)
                feature = features[key]
                # create sequences for this image
                X1, X2, y = create_sequences(tokenizer, max_length, desc_list, feature, vocab_size)
                for i in range(len(X1)):
                    yield ({'input_1': X1[i], 'input_2': X2[i]}, y[i])

    output_signature = (
        {   'input_1': tf.TensorSpec(shape=(2048,), dtype=tf.float32),
            'input_2': tf.TensorSpec(shape=(max_length,), dtype=tf.int32)},
        tf.TensorSpec(shape=(vocab_size,), dtype=tf.float32)
    )

    data = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    return data.batch(64)

def create_sequences(tokenizer, max_length, desc_list, feature, vocab_size):
    X1, X2, y = [], [], []
    # ensure feature is 1D array
    feat = np.array(feature)
    if feat.ndim == 2 and feat.shape[0] == 1:
        feat = feat[0]
    for desc in desc_list:
        seq = tokenizer.texts_to_sequences([desc])[0]
        for i in range(1, len(seq)):
            in_seq, out_seq = seq[:i], seq[i]
            in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
            out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]

            X1.append(feat)
            X2.append(in_seq)
            y.append(out_seq)
    return np.array(X1), np.array(X2), np.array(y)


dataset = data_generator(train_description, train_features, tokenizer, max_length, vocab_size)

for (a, b) in dataset.take(1):
    print(a['input_1'].shape)
    print(a['input_2'].shape)
    print(b.shape)
    break


def define_model(vocab_size, max_length):
    inputs1 = Input(shape=(2048,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    print(model.summary())
    return model

model = define_model(vocab_size, max_length)
epochs = 10
os.makedirs('models', exist_ok=True)

for i in range(epochs):
    dataset = data_generator(train_description, train_features, tokenizer, max_length, vocab_size)
    model.fit(dataset, epochs=1, steps_per_epoch=len(train_description)//64)
    model.save('models/model_' + str(i) + 'epochs.h5')

    