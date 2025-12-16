''' from sklearn.feature_extraction.text import TfidfVectorizer
d0='apple love India'
d1='apple love'
string=[d0,d1]
tfidf=TfidfVectorizer()
result=tfidf.fit_transform(string)
for ele1, ele2 in zip(tfidf.get_feature_names_out(),tfidf.idf_):
    # print(f'{ele1}:{ele2}')
    pass
print('word Index')
print(tfidf.vocabulary_)
print('TF-idf matrix')
print(result.toarray()) '''


# AutoEncoder

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, losses
from tensorflow.keras.models import Model
from keras.datasets import mnist

# Load MNIST dataset
(x_train, _), (x_test, _) = mnist.load_data()
x_train=x_train.astype('float32') / 255.
x_test=x_test.astype('float32') / 255.
x_train=np.reshape(x_train, (len(x_train), 28, 28, 1))  
x_test=np.reshape(x_test, (len(x_test), 28, 28, 1))


