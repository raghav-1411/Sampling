from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

def get_models():
    return {
        "M1": LogisticRegression(max_iter=1000),
        "M2": DecisionTreeClassifier(),
        "M3": RandomForestClassifier(),
        "M4": SVC(),
        "M5": KNeighborsClassifier()
    }
