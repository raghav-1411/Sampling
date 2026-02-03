from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
from imblearn.ensemble import BalancedBaggingClassifier

def sampling1(X, y):
    return RandomOverSampler().fit_resample(X, y)

def sampling2(X, y):
    return SMOTE().fit_resample(X, y)

def sampling3(X, y):
    return RandomUnderSampler().fit_resample(X, y)

def sampling4(X, y):
    return SMOTETomek().fit_resample(X, y)

def sampling5(X, y):
    return RandomOverSampler(sampling_strategy=0.8).fit_resample(X, y)
