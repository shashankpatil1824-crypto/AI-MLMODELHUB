import pandas as pd
import numpy as np
import re
import emoji
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer , CountVectorizer
from sklearn.metrics import accuracy_score  , classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier , GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB , MultinomialNB
import os
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

nltk.download('stopwords')

def nlp_data(data , target):
    data['text']  = data.drop(f'{target}' , axis = 1)

    charts_folder = "static/charts"
    os.makedirs(charts_folder, exist_ok=True)  # Ensure the folder exists
    graph_files = []  # Store graph filenames

    code = f'''
# We are taking the name of the main columns as text



import pandas as pd
import numpy as np
import re
import emoji
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer , CountVectorizer
from sklearn.metrics import accuracy_score  , classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier , GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB , MultinomialNB


nltk.download('stopwords')

stopwords = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
stemmer = PorterStemmer()

data = pd.read_csv("Your path")

data['text']  = data.drop('{target}' , axis = 1)

data.head()

data.sample(10)

data.shape

data.info()

data.{target}.value_counts()

data.dropna(inplace = True)

'''
    null_placeholders = ["-", "?", "N/A", "NA", ""]
    data.replace(null_placeholders, np.nan, inplace=True)
    code += f'''null_placeholders = ["-", "?", "N/A", "NA", ""]    # Checking if null is present in the data with differet face\n\n'''
    code += f"data.replace(null_placeholders, np.nan, inplace=True)\n\n"

    data.dropna(inplace = True)

    if data.duplicated().sum() > 0:
        data.drop_duplicates(inplace = True)
        code += "data.duplicated().sum()\n\n"
        code += "data.drop_duplicates(inplace = True)\n\n"


    stopword = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
    stemmer = PorterStemmer()

    # Word Count Distribution
    data['word_count'] = data['text'].apply(lambda x: len(x.split()))
    plt.figure(figsize=(10, 5))
    sns.histplot(data['word_count'], bins=30, kde=True, color='blue')
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.title("Word Count Distribution")
    word_count_graph = os.path.join(charts_folder, "word_count.png")
    plt.savefig(word_count_graph)
    graph_files.append("word_count.png")
    plt.close()

    # Most Common Words
    word_list = " ".join(data['text']).split()
    word_freq = Counter(word_list)
    common_words = word_freq.most_common(20)
    words, counts = zip(*common_words)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=list(words), y=list(counts))
    plt.xticks(rotation=45)
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    plt.title("Most Common Words in Dataset")
    common_words_graph = os.path.join(charts_folder, "common_words.png")
    plt.savefig(common_words_graph)
    graph_files.append("common_words.png")
    plt.close()

    def clean_text(text):
        text = text.lower()
        text = text.strip()
        text = re.sub(r'\n', ' ', text)
        text = re.sub(r'[^A-Za-z0-9\s!?.,]', '', text)
        text = " ".join(stemmer.stem(emoji.demojize(word)) for word in text.split() if word not in stopword)
        return text

    data['text'] = data['text'].apply(clean_text)

    code += f'''
def clean_text(text):
        text = text.lower()
        text = text.strip()
        text = re.sub(r'/n', ' ', text)
        text = re.sub(r'[^A-Za-z0-9\s!?.,]', '', text)
        text = " ".join(stemmer.stem(emoji.demojize(word)) for word in text.split() if word not in stopwords)
        return text\n\n

data['text'].apply(clean_text)
'''

    
    x = data.drop([f'{target}'] , axis = 1)
    y = data[f'{target}']
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


    count_v = CountVectorizer(max_features=1000)
    tfidf = TfidfVectorizer(max_features=1000)

    X_train_cv = count_v.fit_transform(X_train['text']).toarray()
    X_test_cv = count_v.transform(X_test['text']).toarray()


    X_train_tf = tfidf.fit_transform(X_train['text']).toarray()
    X_test_tf = tfidf.transform(X_test['text']).toarray()


    models = [RandomForestClassifier() , GradientBoostingClassifier() , 
              LogisticRegression() , GaussianNB() , MultinomialNB()]
    
    for i in models:
        print(f"Using {i} as model and Count Vectorizer")
        i.fit(X_train_cv , y_train)
        ypred = i.predict(X_test_cv)
        print(classification_report(y_test , ypred))

        print(f"Using {i} as model and tfidf vectorizer")
        i.fit(X_train_tf , y_train)
        ypred = i.predict(X_test_tf)
        print(classification_report(y_test , ypred))


    code += f'''
x = data.drop([f'{target}'] , axis = 1)
y = data[f'{target}']
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


count_v = CountVectorizer(max_features=1000)
tfidf = TfidfVectorizer(max_features=1000)

X_train_cv = count_v.fit_transform(X_train['text']).toarray()
X_test_cv = count_v.transform(X_test['text']).toarray()


X_train_tf = tfidf.fit_transform(X_train['text']).toarray()
X_test_tf = tfidf.transform(X_test['text']).toarray()


models = [RandomForestClassifier() , GradientBoostingClassifier() , 
            LogisticRegression() , GaussianNB() , MultinomialNB()]

for i in models:
    print(f"Using {i} as model and Count Vectorizer")
    i.fit(X_train_cv , y_train)
    ypred = i.predict(X_test_cv)
    print(classification_report(y_test , ypred))

    print(f"Using {i} as model and tfidf vectorizer")
    i.fit(X_train_tf , y_train)
    ypred = i.predict(X_test_tf)
    print(classification_report(y_test , ypred))
'''
    return code , graph_files


if __name__ == "__main__":
    import pandas as pd
    # Convert to DataFrame
    df = pd.read_csv("data\external\spam_or_not_spam.csv")

    code = nlp_data(data=df , target="label")
    print(code)
