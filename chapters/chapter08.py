## Chapter 8: Applying Machine Learning to Sentiment Analysis
import matplotlib.pyplot as plt
from plotting.visualize import PlotConfig, plot_decision_regions
PlotConfig.enable_svg()


# obtaining the movie review dataset 

# import tarfile

# with tarfile.open(r'data/aclImdb_v1.tar.gz', 'r:gz') as tar:
#     tar.extractall() # add path parameter


##---- Preprocessing the movie dataset into a more convenient format

# import pyprind 
from tqdm.notebook import tqdm
import pandas as pd 
import os 
import sys 

basepath = r'data/aclImdb'

labels = {'pos': 1, 'neg': 0}
# pbar = pyprind.ProgBar(50000, stream=sys.stdout) # type: ignore
# df = pd.DataFrame()

# rows = []
# for s in ('test','train'):
#     for l in ('pos', 'neg'):
#         path = os.path.join(basepath, s, l)
#         for file in sorted(os.listdir(path)):
#             with open(os.path.join(path, file), 'r', encoding='utf-8') as infile:
#                 txt = infile.read()
#             # x = pd.DataFrame([[txt, labels[l]]], columns=['review', 'sentiment'])
#             # df = pd.concat([df, x], ignore_index=False)
#             rows.append([txt, labels[l]])
#             pbar.update()

rows = []
for s in ('test','train'):
    for l in ('pos', 'neg'):
        path = os.path.join(basepath, s, l)
        for file in  tqdm(sorted(os.listdir(path)), desc=f"{s}/{l}"):
            with open(os.path.join(path, file), 'r', encoding='utf-8') as infile:
                txt = infile.read()
            # x = pd.DataFrame([[txt, labels[l]]], columns=['review', 'sentiment'])
            # df = pd.concat([df, x], ignore_index=False)
            rows.append([txt, labels[l]])

df = pd.DataFrame(rows, columns=["review", "sentiment"])

import numpy as np 
np.random.seed(0)
# df = df.reindex(np.random.permutation(df.index))
# df.to_csv(r'data/movie_data.csv', index =False, encoding='utf-8')

df = pd.read_csv(r'data/movie_data.csv', encoding='utf-8')
# the following column renaming is necessary on some computers:
# df = df.rename(columns={'0': 'review', '1': 'sentiment'})
df.head(3)

df.shape

## ------------------------------------------------------------------Introducing the bag of words model 

## transforming words into feature vectors 

import numpy as np 
from sklearn.feature_extraction.text import CountVectorizer
from pprint import pprint

count = CountVectorizer() #ngram_range=(1,1)
docs = np.array(['The sun is shining',
                 'The weather is sweet',
                 'The sun is shining, the weather is sweet, and one and one is two'])
bag = count.fit_transform(docs)
pprint(count.vocabulary_)

print(bag.toarray()) # type: ignore


## assesing world relevancy via term ferequency-inverse document frequency

from sklearn.feature_extraction.text import TfidfTransformer
tfidf = TfidfTransformer(use_idf=True,
                         norm='l2',
                         smooth_idf=True)
np.set_printoptions(precision=2)
pprint(tfidf.fit_transform(count.fit_transform(docs)).toarray()) # type: ignore

##------- cleaning text data 

pprint(df.loc[0,'review'][-50:]) # type: ignore

import re 

def preprocessor(text):
    text = re.sub('<[^>]*>', '', text)
    emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)',
                           text)
    text = (re.sub(r'[\W]+', ' ', text.lower()) +
            ' '.join(emoticons).replace('-', ''))
    return text

preprocessor(df.loc[0, 'review'][-50:]) # type: ignore
preprocessor('</a>This :) is :( a test :-)!')

df['review'] = df['review'].apply(preprocessor)

##-------- processing documents into tokens 

def tokenizer(text):
    return text.split()
tokenizer('runners like runing and thus they run')

from nltk.stem.porter import PorterStemmer
porter = PorterStemmer()

def tokenizer_porter(text):
    return [porter.stem(word) for word in text.split()]

tokenizer_porter('runners like running and thus they run')

## remvoing stop word

import nltk 
nltk.download('stopwords')

from nltk.corpus import stopwords

stop = stopwords.words('english')
[w for w in tokenizer_porter('a runner likes running and runs a lot') if w not in stop]

##------ training a logistic regression model for document classification

X_train = df.loc[:25000, 'review'].to_numpy()
y_train = df.loc[:25000, 'sentiment'].to_numpy()
X_test = df.loc[25000:, 'review'].to_numpy()
y_test = df.loc[25000:, 'sentiment'].to_numpy()

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(strip_accents=None,
                        lowercase=False,
                        preprocessor=None)

small_param_grid = [
    {
        'vect__ngram_range': [(1, 1)],
        'vect__stop_words': [None],
        'vect__tokenizer': [tokenizer, tokenizer_porter],
        'clf__penalty' : ['l2'],
        'clf__C': [1.0, 10.0]
    },
    {
        'vect__ngram_range': [(1, 1)],
        'vect__stop_words': [stop, None],
        'vect__tokenizer': [tokenizer],
        'vect__use_idf': [False],
        'vect__norm': [None],
        'clf__penalty' : ['l2'],
        'clf__C': [1.0, 10.0]
    }
]

lr_tfidf = Pipeline([
    ('vect', tfidf), 
    ('clf', LogisticRegression(solver='liblinear'))
    ])

gs_lr_tfidf = GridSearchCV(lr_tfidf, small_param_grid, scoring='accuracy', cv=5,verbose=2, n_jobs=10)

gs_lr_tfidf.fit(X_train, y_train)

pprint(f'Best Parameter set: {gs_lr_tfidf.best_params_}')

print(f'CV Accuracy: {gs_lr_tfidf.best_score_:.3f}')
clf = gs_lr_tfidf.best_estimator_
print(f'Test Accuracy: {clf.score(X_test, y_test):.3f}')


## working with bigger data - online algorithms and out-of-core learning 

import numpy as np 
import re 
from nltk.corpus import stopwords

stop = stopwords.words('english')
def tokenizer(text):
    text = re.sub('<[^>]*>', '', text)
    emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)',
                           text)
    text = (re.sub(r'[\W]+', ' ', text.lower()) +
            ' '.join(emoticons).replace('-', ''))
    tokenized = [w for w in text.split() if w not in stop]
    return tokenized 

def stream_docs(path):
    with open(path, 'r', encoding='utf-8') as csv:
        next(csv) # skip header
        for line in csv:
            text, label = line[:-3], int(line[-2])
            yield text, label 

next(stream_docs(path=r'data/movie_data.csv'))

def get_minibatch(doc_stream, size):
    docs, y = [], []
    try:
        for _ in range(size):
            text, label = next(doc_stream)
            docs.append(text)
            y.append(label)
    except StopIteration:
        return None, None
    return docs, y

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

vect = HashingVectorizer(decode_error='ignore',
                         n_features=2**21,
                         preprocessor=None,
                         tokenizer=tokenizer)
clf = SGDClassifier(loss='log_loss',random_state=1)
doc_stream= stream_docs(path=r'data/movie_data.csv')

# out of core learning 

classes = np.array([0, 1])
for _ in tqdm(range(45), desc="Training minibatches"):
    X_train, y_train = get_minibatch(doc_stream, size=1000)
    if not X_train:
        break
    X_train = vect.transform(X_train)
    clf.partial_fit(X_train, y_train, classes=classes) # type: ignore

X_test , y_test = get_minibatch(doc_stream,size=5000)
X_test = vect.transform(X_test) # type: ignore

print(f'Accuracy Train: {clf.score(X_train,y_train):.3f}' ) # type: ignore
print(f'Accuracy Test: {clf.score(X_test,y_test):.3f}' ) # type: ignore

# finally we can use the last 5k documents to update our model

clf = clf.partial_fit(X_test, y_test) # type: ignore
print(f'Accuracy Train: {clf.score(X_train,y_train):.3f}' ) # type: ignore
print(f'Accuracy Test: {clf.score(X_test,y_test):.3f}' ) # type: ignore



## -----------------Topic modeling with latent Dirichlet allocation 

## Decomposing text documents with LDA

## LDA with scikit-learn 

import pandas as pd 
df = pd.read_csv(r'data/movie_data.csv', encoding='utf-8')


from sklearn.feature_extraction.text import CountVectorizer

count = CountVectorizer(stop_words='english',
                        max_df=.1,
                        max_features=5000)
X = count.fit_transform(df['review'].to_numpy()) # bag of words matrix

from sklearn.decomposition import LatentDirichletAllocation

lda = LatentDirichletAllocation(n_components=10,
                                random_state=123,
                                learning_method='batch',
                                n_jobs=-1)
X_topics = lda.fit_transform(X)

lda.components_.shape

n_top_words = 5
feature_names = count.get_feature_names_out()
for topic_idx, topic in enumerate(lda.components_):
    print(f'Topic {(topic_idx + 1)}:')
    print(' '.join([feature_names[i] for i in topic.argsort()[:-n_top_words -1:-1]])) # type: ignore

horror = X_topics[:,3].argsort()[::-1]
for iter_idx , movie_idx in enumerate(horror[:3]):
    print(f'\nHorror movie #{(iter_idx +1)}:')
    print(df['review'][movie_idx][:300],'...')



