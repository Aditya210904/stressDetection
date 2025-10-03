import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle

from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from flask import *
import nltk
from catboost import CatBoostClassifier
from nltk.corpus import stopwords
nltk.download('stopwords')
app=Flask(__name__)
app.config['SECRET_KEY']='mouli'

def encoding(file):
    enc=LabelEncoder()
    file=enc.fit_transform(file)
    return file



def splitting(file):
    global X_train,X_test,y_train,y_test
    X,y=file
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=52)
    return file


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/index',methods=['GET','POST'])
def index():
    print('aa')
    data=pd.read_csv('Dataset/dataset.csv')
    data_enc = encoding(data['subreddit'])
    data['reddit'] = data_enc
    data.drop(['subreddit'], axis=1, inplace=True)
    ps=PorterStemmer()
    cv=CountVectorizer()