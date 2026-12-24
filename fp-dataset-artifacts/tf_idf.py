from sklearn.feature_extraction.text import TfidfVectorizer
import torch

import json
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
import numpy as np

nltk.download("punkt")
nltk.download("punkt_tab")
# The project outline and design is  my own but edited the code with help from ChatGPT-4 and co-pilot
# The code in this file was debugged with ChatGPT-4 to fix runtime errors 
# during training with TFIDF bias model some comments and code snips were prompted by co-pilot/GPT

#Some of the comments were prompted by co-pilot and code debugged with ChatGPT-4
#suggested chnages from GPT were incorporated to fix tensor size mismatch errors during training
#
def get_sentences_and_questions(squad_file_path):
    """
    - sentences: all sentences from all contexts
    - questions: corresponding question for each sentence
    """
    sentences = []
    questions = []

    #load the SQuAD JSON
    with open(squad_file_path, "r", encoding="utf-8") as f:
        squad_data = json.load(f)

    for article in squad_data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            context_sentences = sent_tokenize(context) #just readable sentences split

            for qa in paragraph["qas"]:
                question = qa["question"] #question is not tokenized with sent_tokenize. tokenizing question may break its meaning
                #tokenization of question happens later in the pipeline

                # pairs of all sentences in context with this question
                for sent in context_sentences:
                    sentences.append(sent)
                    questions.append(question)

    return sentences, questions

# TF-IDF Bias Model was debugged using ChatGPT-4 and the tensor padding
#erros were fixed with GPT debugging when encoutering errors during training.
class TFIDFBiasQA: #this is unsupervised doenst need answer tokens
    def __init__(self, sentences, questions): #Clark TFIDF
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.vectorizer.fit(sentences + questions)

    def predict(self, contexts, questions):
        """
        contexts: List[str] batch of contexts
        questions: List[str] batch of questions
        return: bias_probs [B, L_context] per-token probabilities
        """

        batch_bias_probs = []

        for ctx, q in zip(contexts, questions):
            sentences = sent_tokenize(ctx)
            ctx_tokens = word_tokenize(ctx)
            q_vec = self.vectorizer.transform([q])
            sentence_scores = []
            token_mapping = []   #list of (start_idx, end_idx) for each sentence in token space

            token_idx = 0
            for sent in sentences:
                sent_tokens = word_tokenize(sent)
                sent_vec = self.vectorizer.transform([sent])

                # cosine similarity (numerator only; denominator handled via sklearn normalization)
                score = (sent_vec @ q_vec.T).toarray().sum()
                #score = (sent_vec @ q_vec.T).toarray()[0,0] / (np.linalg.norm(sent_vec.toarray()) * np.linalg.norm(q_vec.toarray()) + 1e-8) NOT REQUIRED for Clark
                sentence_scores.append(score)   
                 # map sentence to token indices
                start = token_idx
                end = token_idx + len(sent_tokens)
                token_mapping.append((start, end))
                token_idx = end
            
            sentence_scores = np.array(sentence_scores, dtype=np.float32)
            if sentence_scores.sum() == 0:
                sentence_scores = np.ones_like(sentence_scores)
            sentence_scores = sentence_scores / sentence_scores.sum()  #normalize

            #Broadcast sentence score to each token Clark assign sent score to each token
            token_scores = np.zeros(len(ctx_tokens), dtype=np.float32)
            for (start, end), sent_score in zip(token_mapping, sentence_scores):
                token_scores[start:end] = sent_score  # same score for all tokens in the sentenc              
            #to tensor
            batch_bias_probs.append(torch.tensor(token_scores, dtype=torch.float32))

        #Pad batch to max sequence length ----
        max_len = max(len(x) for x in batch_bias_probs)
        padded = torch.zeros(len(batch_bias_probs), max_len, dtype=torch.float32)

        for i, vec in enumerate(batch_bias_probs):
            padded[i, :len(vec)] = vec
        return padded
    